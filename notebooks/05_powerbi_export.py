# %% [markdown]
# # Module 4: Export for the Power BI dashboard
# Writes a small star schema plus the analytics, model and benchmark results as plain CSV files in `powerbi/`.
# See `powerbi/POWERBI_GUIDE.md` for how to load them and build the dashboard.

# %%
import sys, shutil
sys.path.insert(0, "..")
from common import *
import pandas as pd
from pyspark.sql import functions as F

spark = get_spark("Module 4 - Power BI export")
flights = spark.read.parquet(str(PROCESSED / "flights_enriched.parquet"))

# %% [markdown]
# ## Fact table: one row per sampled flight (completed, cancelled and diverted)

# %%
fact = (flights
        .withColumn("FlightKey", F.monotonically_increasing_id() + 1)
        .withColumn("Delayed", F.when(F.col("FlightStatus") == "Completed", F.col("ArrDel15").cast("int")))
        .select("FlightKey", "FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Tail_Number",
                "Origin", "Dest", "Route", "CRSDepTime", "CRSArrTime", "DepHour", "ArrHour", "TimeOfDay",
                "Distance", "DistanceBand", "CRSElapsedTime", "FlightStatus", "CancellationReason",
                "DepDelay", "ArrDelay", "Delayed", "TaxiOut", "TaxiIn", "ActualElapsedTime",
                "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay")).cache()
fact_pd = fact.toPandas()
fact_pd.to_csv(POWERBI / "fact_flights.csv", index=False)

causes = (fact.filter("Delayed = 1")
          .select("FlightKey", F.expr("""stack(5, 'Carrier', CarrierDelay, 'Weather', WeatherDelay,
                     'National Air System', NASDelay, 'Security', SecurityDelay,
                     'Late-arriving aircraft', LateAircraftDelay) AS (Cause, DelayMinutes)"""))
          .filter("DelayMinutes > 0"))
causes.toPandas().to_csv(POWERBI / "fact_delay_causes.csv", index=False)
print("fact_flights:", len(fact_pd), "rows | fact_delay_causes:", causes.count(), "rows")

# %% [markdown]
# ## Dimensions

# %%
pd.read_csv(LOOKUPS / "airlines.csv").to_csv(POWERBI / "dim_airline.csv", index=False)

airports = pd.read_csv(LOOKUPS / "airports.csv")
used = set(fact_pd.Origin) | set(fact_pd.Dest)
airports = airports[airports.AirportCode.isin(used)]
airports.to_csv(POWERBI / "dim_airport.csv", index=False)

dates = pd.DataFrame({"FlightDate": pd.date_range("2024-01-01", "2024-01-31")})
dates["DayOfMonth"] = dates.FlightDate.dt.day
dates["DayName"] = dates.FlightDate.dt.day_name()
dates["DayOfWeek"] = dates.FlightDate.dt.dayofweek + 1   # 1 = Monday, as in BTS
dates["IsWeekend"] = (dates.DayOfWeek >= 6).astype(int)
dates["IsHoliday"] = dates.FlightDate.isin(pd.to_datetime(HOLIDAYS)).astype(int)
dates["Holiday"] = dates.FlightDate.dt.strftime("%Y-%m-%d").map({"2024-01-01": "New Year's Day", "2024-01-15": "Martin Luther King Jr. Day"})
dates["Week"] = "Week " + ((dates.DayOfMonth - 1) // 7 + 1).astype(str)
dates["ModelSet"] = (dates.FlightDate >= TEST_START).map({True: "Test (Jan 25-31)", False: "Train (Jan 1-24)"})
dates["FlightDate"] = dates.FlightDate.dt.date
dates.to_csv(POWERBI / "dim_date.csv", index=False)
print("dim_airline:", 15, "| dim_airport:", len(airports), "| dim_date:", len(dates))

# %% [markdown]
# ## Results tables (analytics, model, benchmark)

# %%
copies = {
    OUTPUTS / "analytics" / "delay_heatmap_day_hour.csv": "agg_heatmap_day_hour.csv",
    OUTPUTS / "analytics" / "delay_causes.csv": "agg_delay_causes.csv",
    OUTPUTS / "ml" / "model_metrics.csv": "ml_model_metrics.csv",
    OUTPUTS / "ml" / "feature_importance.csv": "ml_feature_importance.csv",
    OUTPUTS / "ml" / "test_predictions.csv": "ml_test_predictions.csv",
    OUTPUTS / "benchmark_runtime.csv": "benchmark_runtime.csv",
    OUTPUTS / "benchmark_model_scores.csv": "benchmark_model_scores.csv",
    OUTPUTS / "cleaning_row_counts.csv": "cleaning_row_counts.csv",
}
for src, dst in copies.items():
    shutil.copy(src, POWERBI / dst)
sorted(p.name for p in POWERBI.glob("*.csv"))

# %%
spark.stop()
