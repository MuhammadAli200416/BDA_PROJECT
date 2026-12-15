# %% [markdown]
# # Module 2b: Spark vs pandas / scikit-learn
# Runs the same three tasks on the same 5,000-flight sample in both stacks and compares results and runtime:
# 1. **Cleaning + features:** read the raw sample, separate cancelled/diverted, drop invalid rows, derive features.
# 2. **Aggregation:** delay rate and average delay by airline, origin airport and day of week.
# 3. **Model training:** Random Forest (100 trees, depth 8, balanced class weights) on the same features
#    and the same date split, scored by test AUC and F1.
#
# Each task runs 5 times (after one warm-up run) and the median time is reported. Per the project scope
# the benchmark stays at 5,000 rows.

# %%
import sys, time, statistics
sys.path.insert(0, "..")
from common import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from sklearn.ensemble import RandomForestClassifier as SkRF
from sklearn.metrics import roc_auc_score, f1_score

spark = get_spark("Module 2b - Benchmark")
RAW = PROCESSED / "sample_raw.parquet"
REPEATS = 5

def bench(fn):
    fn()  # warm-up
    times = []
    for _ in range(REPEATS):
        t = time.perf_counter(); out = fn(); times.append(time.perf_counter() - t)
    return statistics.median(times), out

hol = pd.to_datetime(HOLIDAYS)
FEATS_NUM = ["DepHour", "ArrHour", "DayOfWeek", "IsWeekend", "IsHoliday", "Distance", "CRSElapsedTime"]

# %% [markdown]
# ## pandas / scikit-learn

# %%
def pd_clean():
    d = pd.read_parquet(RAW)
    d["FlightDate"] = pd.to_datetime(d["FlightDate"])
    d = d.drop_duplicates(["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime"])
    d = d[(d.Cancelled == 0) & (d.Diverted == 0)]
    d = d.dropna(subset=["DepTime", "ArrTime", "DepDelay", "ArrDelay", "ArrDel15", "ActualElapsedTime"])
    d = d[(d.CRSDepTime % 100 < 60) & (d.ActualElapsedTime > 0) & (d.AirTime > 0) & (d.Distance > 0)].copy()
    d["DepHour"] = (d.CRSDepTime // 100).astype(int) % 24
    d["ArrHour"] = (d.CRSArrTime // 100).astype(int) % 24
    d["IsWeekend"] = d.DayOfWeek.isin([6, 7]).astype(int)
    d["IsHoliday"] = d.FlightDate.isin(hol).astype(int)
    d["Delayed"] = d.ArrDel15.astype(int)
    return d

def pd_agg(d):
    return {k: d.groupby(k).agg(flights=("Delayed", "size"), pct_delayed=("Delayed", "mean"), avg_arr_delay=("ArrDelay", "mean"))
            for k in ["Reporting_Airline", "Origin", "DayOfWeek"]}

def pd_train(d):
    x = pd.get_dummies(d[FEATS_NUM + ["Reporting_Airline"]], columns=["Reporting_Airline"], dtype=float)
    is_test = d.FlightDate >= pd.Timestamp(TEST_START)
    m = SkRF(n_estimators=100, max_depth=8, class_weight="balanced", random_state=SEED, n_jobs=-1)
    m.fit(x[~is_test], d.Delayed[~is_test])
    p = m.predict_proba(x[is_test])[:, 1]
    return {"auc": roc_auc_score(d.Delayed[is_test], p), "f1": f1_score(d.Delayed[is_test], (p >= 0.5).astype(int))}

pd_t_clean, pdf = bench(pd_clean)
pd_t_agg, pd_aggs = bench(lambda: pd_agg(pdf))
pd_t_train, pd_scores = bench(lambda: pd_train(pdf))
print(f"pandas: clean {pd_t_clean:.3f}s, agg {pd_t_agg:.3f}s, train {pd_t_train:.3f}s, rows {len(pdf)}, {pd_scores}")

# %% [markdown]
# ## Spark
# Spark is lazy, so each task ends with an action (`count` / `collect`) to force the work.

# %%
def sp_clean_df():
    d = spark.read.parquet(str(RAW)).withColumn("FlightDate", F.to_date("FlightDate"))
    d = d.dropDuplicates(["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime"])
    d = d.filter((F.col("Cancelled") == 0) & (F.col("Diverted") == 0))
    d = d.dropna(subset=["DepTime", "ArrTime", "DepDelay", "ArrDelay", "ArrDel15", "ActualElapsedTime"])
    d = d.filter((F.col("CRSDepTime") % 100 < 60) & (F.col("ActualElapsedTime") > 0) & (F.col("AirTime") > 0) & (F.col("Distance") > 0))
    return (d.withColumn("DepHour", (F.col("CRSDepTime") / 100).cast("int") % 24)
             .withColumn("ArrHour", (F.col("CRSArrTime") / 100).cast("int") % 24)
             .withColumn("IsWeekend", F.col("DayOfWeek").isin(6, 7).cast("int"))
             .withColumn("IsHoliday", F.col("FlightDate").isin(*[F.lit(h).cast("date") for h in HOLIDAYS]).cast("int"))
             .withColumn("Delayed", F.col("ArrDel15").cast("int")))

sp_t_clean, sp_rows = bench(lambda: sp_clean_df().count())
sdf = sp_clean_df().cache(); sdf.count()

def sp_agg():
    return {k: sdf.groupBy(k).agg(F.count("*").alias("flights"), F.avg("Delayed").alias("pct_delayed"),
                                  F.avg("ArrDelay").alias("avg_arr_delay")).toPandas().set_index(k).sort_index()
            for k in ["Reporting_Airline", "Origin", "DayOfWeek"]}
sp_t_agg, sp_aggs = bench(sp_agg)

auc_eval = BinaryClassificationEvaluator(labelCol="Delayed", metricName="areaUnderROC")
def sp_train():
    tr = sdf.filter(F.col("FlightDate") < F.lit(TEST_START).cast("date"))
    te = sdf.filter(F.col("FlightDate") >= F.lit(TEST_START).cast("date"))
    n, pos = tr.count(), tr.filter("Delayed=1").count()
    tr = tr.withColumn("w", F.when(F.col("Delayed") == 1, n / (2 * pos)).otherwise(n / (2 * (n - pos))))
    pipe = Pipeline(stages=[StringIndexer(inputCol="Reporting_Airline", outputCol="al_idx", handleInvalid="keep"),
                            OneHotEncoder(inputCol="al_idx", outputCol="al_oh"),
                            VectorAssembler(inputCols=FEATS_NUM + ["al_oh"], outputCol="features"),
                            RandomForestClassifier(labelCol="Delayed", weightCol="w", numTrees=100, maxDepth=8, seed=SEED)])
    p = pipe.fit(tr).transform(te).cache()
    tp = p.filter("Delayed=1 AND prediction=1").count(); fp = p.filter("Delayed=0 AND prediction=1").count()
    fn = p.filter("Delayed=1 AND prediction=0").count()
    return {"auc": auc_eval.evaluate(p), "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0}
sp_t_train, sp_scores = bench(sp_train)
print(f"Spark: clean {sp_t_clean:.3f}s, agg {sp_t_agg:.3f}s, train {sp_t_train:.3f}s, rows {sp_rows}, {sp_scores}")

# %% [markdown]
# ## Do both stacks give the same results?

# %%
checks = []
for k in ["Reporting_Airline", "Origin", "DayOfWeek"]:
    a, b = pd_aggs[k].sort_index(), sp_aggs[k]
    b.index = b.index.astype(a.index.dtype)
    checks.append({"aggregation": f"by {k}", "groups_pandas": len(a), "groups_spark": len(b),
                   "max_abs_diff_delay_rate": float((a.pct_delayed - b.pct_delayed).abs().max()),
                   "max_abs_diff_avg_delay": float((a.avg_arr_delay - b.avg_arr_delay).abs().max())})
checks = pd.DataFrame(checks)
print("Clean rows: pandas", len(pdf), "| Spark", sp_rows)
checks

# %% [markdown]
# ## Runtime and model comparison

# %%
bm = pd.DataFrame([
    {"task": "Cleaning + features", "pandas_s": pd_t_clean, "spark_s": sp_t_clean},
    {"task": "Aggregation (3 group-bys)", "pandas_s": pd_t_agg, "spark_s": sp_t_agg},
    {"task": "Random Forest train + score", "pandas_s": pd_t_train, "spark_s": sp_t_train},
])
bm["spark_slower_x"] = (bm.spark_s / bm.pandas_s).round(1)
bm["rows"] = SAMPLE_SIZE
scores = pd.DataFrame([{"stack": "scikit-learn", **pd_scores}, {"stack": "Spark MLlib", **sp_scores}])
bm.round(4).to_csv(OUTPUTS / "benchmark_runtime.csv", index=False)
scores.round(4).to_csv(OUTPUTS / "benchmark_model_scores.csv", index=False)
checks.to_csv(OUTPUTS / "benchmark_result_check.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4))
bm.set_index("task")[["pandas_s", "spark_s"]].rename(columns={"pandas_s": "pandas / scikit-learn", "spark_s": "Spark"}).plot(kind="barh", ax=ax)
ax.set_xscale("log"); ax.set_xlabel("median seconds (log scale), 5,000 flights"); ax.set_ylabel(""); ax.set_title("Runtime: Spark vs pandas")
plt.tight_layout(); plt.savefig(FIGURES / "benchmark_runtime.png", dpi=120); plt.close()
display(Image(filename=str(FIGURES / "benchmark_runtime.png")))
display(bm.round(4), scores.round(4))

# %% [markdown]
# ## Discussion: how each scales
# * At 5,000 rows the whole dataset fits in a few MB of memory, so pandas and scikit-learn win every task:
#   Spark pays fixed costs for query planning, task scheduling and moving data between the JVM and Python
#   that are much larger than the actual work.
# * Both stacks produce the same cleaned row count and the same aggregates (differences are 0 up to
#   floating-point rounding). The two Random Forests are different implementations, so their scores are close but not identical.
# * pandas and scikit-learn run in a single process and need the whole dataset in RAM, so they stop working
#   once the data outgrows one machine's memory. Spark splits the data into partitions and processes them in
#   parallel across cores or a cluster, reading only needed columns from Parquet, so its runtime grows roughly
#   linearly with data size and can be cut by adding executors. The fixed overhead seen here becomes negligible
#   at the scale of the full year of BTS data (~7 million flights) or the multi-decade archive.
# * Conclusion: **pandas wins at 5k; Spark pays off at scale.**

# %%
spark.stop()
