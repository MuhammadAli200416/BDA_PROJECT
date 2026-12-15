# %% [markdown]
# # Module 3: Delay Prediction with Spark MLlib
# Predicts whether a completed flight arrives 15+ minutes late (`Delayed`), using only information
# known before departure. Compares Logistic Regression, Random Forest and Gradient-Boosted Trees.
#
# * **Split by date:** Jan 1-24 train, Jan 25-31 (last week) test.
# * **No leakage:** no actual times, departure delay, taxi times or delay causes are used. Airline and
#   airport delay statistics are computed from the training weeks only.
# * **Class imbalance:** about 23% of flights are delayed, so each class is weighted inversely to its frequency.
# * **Tuning:** 3-fold cross-validation on the training weeks, selecting by AUC.

# %%
import sys, time, json, shutil
sys.path.insert(0, "..")
from common import *
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = get_spark("Module 3 - MLlib")
ML_OUT = OUTPUTS / "ml"; ML_OUT.mkdir(exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)

df = spark.read.parquet(str(PROCESSED / "flights_clean.parquet"))
train = df.filter(F.col("IsTestWeek") == 0)
test = df.filter(F.col("IsTestWeek") == 1)
split = pd.DataFrame([
    ["train (Jan 1-24)", train.count(), train.agg(F.avg("Delayed")).first()[0]],
    ["test (Jan 25-31)", test.count(), test.agg(F.avg("Delayed")).first()[0]]], columns=["set", "flights", "delay_rate"])
split

# %% [markdown]
# ## Feature selection
# | Feature | Why |
# |---|---|
# | Airline (one-hot) | carriers differ strongly in delay rate |
# | Time of day (one-hot), scheduled departure and arrival hour | delays build up during the day |
# | Day of week, weekend flag, holiday flag, days to nearest holiday | calendar effects |
# | Distance, scheduled elapsed time | route length |
# | Airline / origin / destination delay rate, origin and destination traffic | **airline and airport statistics**, computed on the training weeks only and smoothed toward the overall rate |
#
# Day of month is left out of the model: with a date-based split, every test day (25-31) is outside the
# training range, so the model could only extrapolate from it. Origin and destination codes are represented
# by their statistics rather than one-hot columns (300+ airports for ~3,500 training flights).

# %%
global_rate = train.agg(F.avg("Delayed")).first()[0]
K = 20  # smoothing strength: groups with few flights are pulled toward the overall rate

def rate_table(col, name):
    return (train.groupBy(col).agg(F.count("*").alias(f"{name}_flights"), F.sum("Delayed").alias("_d"))
            .withColumn(f"{name}_delay_rate", (F.col("_d") + K * global_rate) / (F.col(f"{name}_flights") + K))
            .drop("_d"))

stats = {"Reporting_Airline": rate_table("Reporting_Airline", "airline"),
         "Origin": rate_table("Origin", "origin"),
         "Dest": rate_table("Dest", "dest")}

def add_stats(d):
    for col, t in stats.items():
        d = d.join(F.broadcast(t), col, "left")
    for c in ["airline", "origin", "dest"]:
        d = d.fillna({f"{c}_delay_rate": global_rate, f"{c}_flights": 0})
    return d

train_f, test_f = add_stats(train).cache(), add_stats(test).cache()

n, n_pos = train_f.count(), train_f.filter("Delayed = 1").count()
w_pos, w_neg = n / (2 * n_pos), n / (2 * (n - n_pos))
weigh = lambda d: d.withColumn("weight", F.when(F.col("Delayed") == 1, w_pos).otherwise(w_neg))
train_f, test_f = weigh(train_f), weigh(test_f)
print(f"Class weights: delayed={w_pos:.2f}, on-time={w_neg:.2f}")

cat_cols = ["Reporting_Airline", "TimeOfDay"]
num_cols = ["DepHour", "ArrHour", "DayOfWeek", "IsWeekend", "IsHoliday", "DaysToNearestHoliday",
            "Distance", "CRSElapsedTime", "airline_delay_rate", "origin_delay_rate", "dest_delay_rate",
            "origin_flights", "dest_flights"]
indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cat_cols]
encoder = OneHotEncoder(inputCols=[c + "_idx" for c in cat_cols], outputCols=[c + "_oh" for c in cat_cols])
assembler = VectorAssembler(inputCols=[c + "_oh" for c in cat_cols] + num_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features")
prep = [*indexers, encoder, assembler, scaler]

# %% [markdown]
# ## Train and tune the three classifiers

# %%
auc_eval = BinaryClassificationEvaluator(labelCol="Delayed", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
lr = LogisticRegression(labelCol="Delayed", weightCol="weight", maxIter=100)
rf = RandomForestClassifier(labelCol="Delayed", weightCol="weight", seed=SEED)
gbt = GBTClassifier(labelCol="Delayed", weightCol="weight", seed=SEED)

grids = {
    "Logistic Regression": (lr, ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.1])
                                                  .addGrid(lr.elasticNetParam, [0.0, 0.5]).build()),
    "Random Forest": (rf, ParamGridBuilder().addGrid(rf.numTrees, [100, 200])
                                            .addGrid(rf.maxDepth, [5, 8]).build()),
    "Gradient-Boosted Trees": (gbt, ParamGridBuilder().addGrid(gbt.maxIter, [30, 60])
                                                      .addGrid(gbt.maxDepth, [3, 5])
                                                      .addGrid(gbt.stepSize, [0.05, 0.1]).build()),
}

def metrics(pred):
    c = pred.groupBy("Delayed", "prediction").count().toPandas()
    get = lambda y, p: int(c[(c.Delayed == y) & (c.prediction == p)]["count"].sum())
    tp, fp, tn, fn = get(1, 1.0), get(0, 1.0), get(0, 0.0), get(1, 0.0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / (tp + tn + fp + fn), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "auc": auc_eval.evaluate(pred), "tp": tp, "fp": fp, "tn": tn, "fn": fn}

results, fitted, preds = [], {}, {}
for name, (est, grid) in grids.items():
    t = time.time()
    cv = CrossValidator(estimator=Pipeline(stages=prep + [est]), estimatorParamMaps=grid,
                        evaluator=auc_eval, numFolds=3, seed=SEED, parallelism=4)
    model = cv.fit(train_f)
    secs = time.time() - t
    best = model.bestModel
    pred = best.transform(test_f).cache()
    m = metrics(pred)
    best_params = {p.name: v for p, v in best.stages[-1].extractParamMap().items()
                   if p.name in ("regParam", "elasticNetParam", "numTrees", "maxDepth", "maxIter", "stepSize")}
    results.append({"model": name, **m, "cv_auc": max(model.avgMetrics), "train_seconds": round(secs, 1),
                    "best_params": json.dumps(best_params)})
    fitted[name], preds[name] = best, pred
    print(f"{name}: test AUC={m['auc']:.3f} F1={m['f1']:.3f} ({secs:.0f}s, {best_params})")

res = pd.DataFrame(results)
base = test_f.count()
res = pd.concat([res, pd.DataFrame([{"model": "Baseline (always on time)", "accuracy": 1 - test_f.agg(F.avg("Delayed")).first()[0],
                                     "precision": 0, "recall": 0, "f1": 0, "auc": 0.5}])], ignore_index=True)
res.round(3).to_csv(ML_OUT / "model_metrics.csv", index=False)
res.round(3)

# %% [markdown]
# ## Comparison and confusion matrices

# %%
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
m = res.iloc[:3].melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1", "auc"])
sns.barplot(data=m, x="variable", y="value", hue="model", ax=ax[0])
ax[0].set_title("Test-week metrics"); ax[0].set_xlabel(""); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=7)
for i, r in res.iloc[:3].iterrows():
    cm = [[r.tn, r.fp], [r.fn, r.tp]]
    sns.heatmap(cm, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax[i + 1],
                xticklabels=["on time", "delayed"], yticklabels=["on time", "delayed"])
    ax[i + 1].set_title(r.model); ax[i + 1].set_xlabel("predicted"); ax[i + 1].set_ylabel("actual")
plt.tight_layout(); plt.savefig(FIGURES / "model_comparison.png", dpi=120); plt.close()
display(Image(filename=str(FIGURES / "model_comparison.png")))

# %% [markdown]
# ## Feature importance

# %%
def feature_names(model):
    attrs = model.transform(train_f.limit(1)).schema["raw_features"].metadata["ml_attr"]["attrs"]
    names = sorted([a for group in attrs.values() for a in group], key=lambda a: a["idx"])
    return [a["name"] for a in names]

rows = []
for name, model in fitted.items():
    names = feature_names(model)
    clf = model.stages[-1]
    vals = clf.coefficients.toArray() if name == "Logistic Regression" else clf.featureImportances.toArray()
    for f, v in zip(names, vals):
        rows.append({"model": name, "feature": f, "importance": float(abs(v)) if name == "Logistic Regression" else float(v),
                     "signed_value": float(v)})
fi = pd.DataFrame(rows)
fi["importance_norm"] = fi.groupby("model")["importance"].transform(lambda s: s / s.sum())
fi.sort_values(["model", "importance_norm"], ascending=[True, False]).round(4).to_csv(ML_OUT / "feature_importance.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(18, 5))
for i, name in enumerate(fitted):
    top = fi[fi.model == name].nlargest(12, "importance_norm")
    sns.barplot(data=top, y="feature", x="importance_norm", ax=ax[i], color="#4C72B0")
    ax[i].set_title(name + (" (|standardised coef|)" if name == "Logistic Regression" else "")); ax[i].set_ylabel(""); ax[i].set_xlabel("relative importance")
plt.tight_layout(); plt.savefig(FIGURES / "feature_importance.png", dpi=120); plt.close()
display(Image(filename=str(FIGURES / "feature_importance.png")))

# %% [markdown]
# ## Why the test-week scores are lower than cross-validation
# The training weeks include the mid-January 2024 winter storms (delay rates of 30-50% on several days),
# while the last week of January was calm (about 13% delayed). Cross-validation mixes days from the same
# period, so it scores higher than the honest date-based test. For comparison only, the same tuned
# pipelines are refit on a random 80/20 split of all four weeks: the gap shows how much of the difficulty comes
# from the change in conditions between weeks rather than from the models.
# The random-split numbers are slightly optimistic: the airline and airport statistics were computed on the
# training weeks, which overlap with the random test rows.

# %%
all_f = add_stats(df).withColumn("weight", F.when(F.col("Delayed") == 1, w_pos).otherwise(w_neg))
# note: statistics here still come from the training weeks; this split is for discussion only
rtrain, rtest = all_f.randomSplit([0.8, 0.2], seed=SEED)
shift = []
for name, best in fitted.items():
    clf = {"Logistic Regression": lr, "Random Forest": rf, "Gradient-Boosted Trees": gbt}[name].copy()
    for k, v in json.loads(res.set_index("model").loc[name, "best_params"]).items():
        clf.set(clf.getParam(k), v)
    rp = Pipeline(stages=prep + [clf]).fit(rtrain).transform(rtest)
    shift.append({"model": name, "date_split_test_auc": res.set_index("model").loc[name, "auc"],
                  "random_split_test_auc": auc_eval.evaluate(rp)})
shift = pd.DataFrame(shift).round(3)
shift.to_csv(ML_OUT / "date_vs_random_split_auc.csv", index=False)
shift

# %% [markdown]
# ## Save the best model and the test-week predictions

# %%
best_name = res.iloc[:3].sort_values("auc", ascending=False).iloc[0].model
print("Best model by test AUC:", best_name)
path = MODELS / "best_delay_model"
shutil.rmtree(path, ignore_errors=True)
fitted[best_name].save(str(path))

prob1 = F.udf(lambda v: float(v[1]), "double")
out = None
for name, p in preds.items():
    part = p.select("FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime",
                    "Delayed", F.col("prediction").cast("int").alias("Predicted"), prob1("probability").alias("ProbDelayed")) \
            .withColumn("Model", F.lit(name))
    out = part if out is None else out.unionByName(part)
out.toPandas().to_csv(ML_OUT / "test_predictions.csv", index=False)
print("Saved", ML_OUT / "test_predictions.csv")

# %%
spark.stop()
