# %% [markdown]
# # Module 1: Data Ingestion & Preprocessing
# Loads the January 2024 BTS On-Time file into Spark, takes a random sample of 5,000 flights,
# stores it as Parquet (compared with CSV), joins airline and airport lookup tables, cleans it
# and engineers the features used by the analytics and ML modules.
#
# Note: the proposal says January 2025; the data available to the team is January 2024, so the
# holiday flag uses the 2024 dates (Jan 1 New Year's Day, Jan 15 Martin Luther King Jr. Day).

# %%
import sys, time, os, shutil
sys.path.insert(0, "..")
from common import *
from pyspark.sql import functions as F, types as T

spark = get_spark("Module 1 - Ingestion")
print("Spark", spark.version)

# %% [markdown]
# ## 1. Load the full month into Spark

# %%
t0 = time.time()
full = spark.read.csv(str(RAW_CSV), header=True, inferSchema=True)
full_count = full.count()
print(f"Full January 2024 file: {full_count:,} flights, {len(full.columns)} columns, loaded in {time.time()-t0:.1f}s")

# %% [markdown]
# ## 2. Lookup tables
# **Airlines:** BTS carrier codes (L_UNIQUE_CARRIERS) for the 15 carriers in the file.
# **Airports:** BTS airport ID, code, city and state come from the BTS file itself (the
# transtats lookup download is blocked from this network); latitude/longitude for the airport map
# come from the public OurAirports dataset (`data/lookups/ourairports_airports.csv`), matched on IATA code.

# %%
airlines_pd = [
    ("9E", "Endeavor Air"), ("AA", "American Airlines"), ("AS", "Alaska Airlines"),
    ("B6", "JetBlue Airways"), ("DL", "Delta Air Lines"), ("F9", "Frontier Airlines"),
    ("G4", "Allegiant Air"), ("HA", "Hawaiian Airlines"), ("MQ", "Envoy Air"),
    ("NK", "Spirit Airlines"), ("OH", "PSA Airlines"), ("OO", "SkyWest Airlines"),
    ("UA", "United Airlines"), ("WN", "Southwest Airlines"), ("YX", "Republic Airways"),
]
airlines = spark.createDataFrame(airlines_pd, ["Reporting_Airline", "AirlineName"])

orig = full.select(F.col("OriginAirportID").alias("AirportID"), F.col("Origin").alias("AirportCode"),
                   F.col("OriginCityName").alias("CityName"), F.col("OriginState").alias("State"),
                   F.col("OriginStateName").alias("StateName"))
dest = full.select(F.col("DestAirportID").alias("AirportID"), F.col("Dest").alias("AirportCode"),
                   F.col("DestCityName").alias("CityName"), F.col("DestState").alias("State"),
                   F.col("DestStateName").alias("StateName"))
airports_bts = orig.union(dest).dropDuplicates(["AirportID"])

oa = (spark.read.csv(str(LOOKUPS / "ourairports_airports.csv"), header=True, inferSchema=True)
      .filter(F.col("iata_code").isNotNull() & F.col("type").isin("large_airport", "medium_airport", "small_airport"))
      .select(F.col("iata_code").alias("AirportCode"), F.col("name").alias("AirportName"),
              F.col("latitude_deg").alias("Latitude"), F.col("longitude_deg").alias("Longitude"),
              "iso_country")
      .filter(F.col("iso_country").isin("US", "PR", "VI", "GU", "AS", "MP"))
      .dropDuplicates(["AirportCode"]).drop("iso_country"))

airports = airports_bts.join(oa, "AirportCode", "left")

# Fallback for codes OurAirports no longer lists under IATA (PBI was re-coded after 2024): match the ICAO ident "K"+code
oa_icao = (spark.read.csv(str(LOOKUPS / "ourairports_airports.csv"), header=True, inferSchema=True)
           .filter(F.col("ident").startswith("K"))
           .select(F.expr("substring(ident, 2, 3)").alias("AirportCode"), F.col("name").alias("AirportName2"),
                   F.col("latitude_deg").alias("Lat2"), F.col("longitude_deg").alias("Lon2"))
           .dropDuplicates(["AirportCode"]))
airports = (airports.join(oa_icao, "AirportCode", "left")
            .withColumn("AirportName", F.coalesce("AirportName", "AirportName2"))
            .withColumn("Latitude", F.coalesce("Latitude", "Lat2"))
            .withColumn("Longitude", F.coalesce("Longitude", "Lon2"))
            .drop("AirportName2", "Lat2", "Lon2")
            .withColumn("AirportName", F.when(F.col("AirportCode") == "PBI", "Palm Beach International Airport")
                                        .otherwise(F.col("AirportName"))))
airports.toPandas().to_csv(LOOKUPS / "airports.csv", index=False)
airlines.toPandas().to_csv(LOOKUPS / "airlines.csv", index=False)
print("Airports:", airports.count(), "| without coordinates:", airports.filter(F.col("Latitude").isNull()).count())
airports.show(5, truncate=False)

# %% [markdown]
# ## 3. Random sample of 5,000 flights

# %%
sample = full.orderBy(F.rand(SEED)).limit(SAMPLE_SIZE).cache()
print("Sampled flights:", sample.count())
compare = (full.agg(F.avg("ArrDel15").alias("delay_rate"), F.avg("Cancelled").alias("cancel_rate"),
                    F.avg("Distance").alias("avg_distance")).withColumn("set", F.lit("full month"))
           .unionByName(sample.agg(F.avg("ArrDel15").alias("delay_rate"), F.avg("Cancelled").alias("cancel_rate"),
                                   F.avg("Distance").alias("avg_distance")).withColumn("set", F.lit("5k sample"))))
compare.show()  # the sample is representative of the full month

# %% [markdown]
# ## 4. Parquet conversion and CSV comparison

# %%
csv_path, pq_path = PROCESSED / "sample_raw_csv", PROCESSED / "sample_raw.parquet"
for p in (csv_path, pq_path):
    shutil.rmtree(p, ignore_errors=True)
sample.coalesce(1).write.csv(str(csv_path), header=True)
sample.coalesce(1).write.parquet(str(pq_path))

def dir_size(p):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.name.startswith((".", "_")))

def timed(fn, n=5):
    best = 1e9
    for _ in range(n):
        t = time.time(); fn(); best = min(best, time.time() - t)
    return best

t_csv = timed(lambda: spark.read.csv(str(csv_path), header=True, inferSchema=True).agg(F.avg("ArrDelay")).collect())
t_pq = timed(lambda: spark.read.parquet(str(pq_path)).agg(F.avg("ArrDelay")).collect())
t_col_csv = timed(lambda: spark.read.csv(str(csv_path), header=True, inferSchema=True).select("Reporting_Airline").distinct().collect())
t_col_pq = timed(lambda: spark.read.parquet(str(pq_path)).select("Reporting_Airline").distinct().collect())

import pandas as pd
fmt = pd.DataFrame({
    "format": ["CSV", "Parquet"],
    "size_kb": [dir_size(csv_path) / 1024, dir_size(pq_path) / 1024],
    "read_avg_arrdelay_s": [t_csv, t_pq],
    "read_one_column_s": [t_col_csv, t_col_pq],
    "schema_kept": ["no (re-inferred)", "yes (stored)"],
}).round(3)
fmt.to_csv(OUTPUTS / "csv_vs_parquet.csv", index=False)
fmt

# %% [markdown]
# ## 5. Lookup joins

# %%
df = spark.read.parquet(str(pq_path))
ap_o = airports.select(F.col("AirportCode").alias("Origin"), F.col("AirportName").alias("OriginAirportName"),
                       F.col("Latitude").alias("OriginLat"), F.col("Longitude").alias("OriginLon"))
ap_d = airports.select(F.col("AirportCode").alias("Dest"), F.col("AirportName").alias("DestAirportName"),
                       F.col("Latitude").alias("DestLat"), F.col("Longitude").alias("DestLon"))
df = (df.join(F.broadcast(airlines), "Reporting_Airline", "left")
        .join(F.broadcast(ap_o), "Origin", "left")
        .join(F.broadcast(ap_d), "Dest", "left"))
print("Rows after joins:", df.count(), "| missing airline name:", df.filter(F.col("AirlineName").isNull()).count(),
      "| missing origin coords:", df.filter(F.col("OriginLat").isNull()).count())

# %% [markdown]
# ## 6. Cleaning
# * Fix types (`FlightDate` as date, hhmm times as integers).
# * Remove duplicates and rows with missing key fields.
# * Remove invalid scheduled times (hour > 23 or minute > 59) and impossible values
#   (non-positive scheduled elapsed time or distance).
# * Separate **cancelled** and **diverted** flights from completed ones.
# * For completed flights, drop rows with missing actual times/delays; delay-cause fields are only
#   reported for delayed flights, so their nulls become 0.

# %%
counts = [("1. sampled", df.count())]
df = df.withColumn("FlightDate", F.to_date("FlightDate"))
for c in ["CRSDepTime", "DepTime", "CRSArrTime", "ArrTime", "WheelsOff", "WheelsOn"]:
    df = df.withColumn(c, F.col(c).cast("int"))

df = df.dropDuplicates(["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin", "Dest", "CRSDepTime"])
counts.append(("2. after duplicate removal", df.count()))

key_cols = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "Distance", "Cancelled", "Diverted"]
df = df.dropna(subset=key_cols)
counts.append(("3. after missing key fields removed", df.count()))

def valid_hhmm(c):
    return (F.col(c) >= 0) & (F.col(c) <= 2400) & ((F.col(c) % 100) < 60)

df = df.filter(valid_hhmm("CRSDepTime") & valid_hhmm("CRSArrTime") & (F.col("CRSElapsedTime") > 0) & (F.col("Distance") > 0))
counts.append(("4. after invalid scheduled times removed", df.count()))

cancelled = df.filter(F.col("Cancelled") == 1)
diverted = df.filter((F.col("Cancelled") == 0) & (F.col("Diverted") == 1))
completed = df.filter((F.col("Cancelled") == 0) & (F.col("Diverted") == 0))
counts += [("   cancelled (separated)", cancelled.count()), ("   diverted (separated)", diverted.count()),
           ("5. completed flights", completed.count())]

cause_cols = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
clean = (completed
         .dropna(subset=["DepTime", "ArrTime", "DepDelay", "ArrDelay", "ArrDel15", "ActualElapsedTime"])
         .filter(valid_hhmm("DepTime") & valid_hhmm("ArrTime") & (F.col("ActualElapsedTime") > 0) & (F.col("AirTime") > 0))
         .fillna(0, subset=cause_cols + ["TaxiOut", "TaxiIn"]))
counts.append(("6. clean completed flights (missing/impossible actual times removed)", clean.count()))

counts_pd = pd.DataFrame(counts, columns=["step", "rows"])
counts_pd.to_csv(OUTPUTS / "cleaning_row_counts.csv", index=False)
counts_pd

# %% [markdown]
# ## 7. Feature engineering
# Only scheduled / calendar information is used for model features (known before departure).

# %%
holidays = [F.lit(h).cast("date") for h in HOLIDAYS]

def add_features(d):
    d = (d.withColumn("DepHour", (F.col("CRSDepTime") / 100).cast("int") % 24)
           .withColumn("ArrHour", (F.col("CRSArrTime") / 100).cast("int") % 24)
           .withColumn("DayOfMonth", F.col("DayofMonth"))
           .withColumn("DayName", F.date_format("FlightDate", "EEEE"))
           .withColumn("IsWeekend", F.col("DayOfWeek").isin(6, 7).cast("int"))
           .withColumn("IsHoliday", F.col("FlightDate").isin(*holidays).cast("int"))
           .withColumn("DaysToNearestHoliday",
                       F.least(*[F.abs(F.datediff("FlightDate", h)) for h in holidays]))
           .withColumn("TimeOfDay", F.when(F.col("DepHour") < 6, "Night (0-5)")
                                     .when(F.col("DepHour") < 12, "Morning (6-11)")
                                     .when(F.col("DepHour") < 18, "Afternoon (12-17)")
                                     .otherwise("Evening (18-23)"))
           .withColumn("Route", F.concat_ws("-", "Origin", "Dest"))
           .withColumn("DistanceBand", F.when(F.col("Distance") < 500, "Short (<500 mi)")
                                         .when(F.col("Distance") < 1500, "Medium (500-1499 mi)")
                                         .otherwise("Long (1500+ mi)"))
           .withColumn("IsTestWeek", (F.col("FlightDate") >= F.lit(TEST_START).cast("date")).cast("int")))
    return d

clean = add_features(clean).withColumn("Delayed", F.col("ArrDel15").cast("int"))

# Status column so the dashboard can show cancellations and diversions too
enriched = add_features(df).withColumn(
    "FlightStatus", F.when(F.col("Cancelled") == 1, "Cancelled").when(F.col("Diverted") == 1, "Diverted").otherwise("Completed"))
enriched = enriched.withColumn(
    "CancellationReason", F.when(F.col("CancellationCode") == "A", "Carrier").when(F.col("CancellationCode") == "B", "Weather")
    .when(F.col("CancellationCode") == "C", "National Air System").when(F.col("CancellationCode") == "D", "Security"))

clean.select("FlightDate", "AirlineName", "Route", "DepHour", "DayName", "IsHoliday", "TimeOfDay",
             "DistanceBand", "ArrDelay", "Delayed").show(8, truncate=False)
clean.groupBy("Delayed").count().show()

# %% [markdown]
# ## 8. Save processed Parquet files

# %%
keep = ["FlightDate", "Year", "Month", "DayOfMonth", "DayOfWeek", "DayName", "IsWeekend", "IsHoliday",
        "DaysToNearestHoliday", "IsTestWeek", "Reporting_Airline", "AirlineName", "Tail_Number",
        "Flight_Number_Reporting_Airline", "Origin", "OriginAirportName", "OriginCityName", "OriginState", "OriginLat", "OriginLon",
        "Dest", "DestAirportName", "DestCityName", "DestState", "DestLat", "DestLon", "Route",
        "CRSDepTime", "CRSArrTime", "DepHour", "ArrHour", "TimeOfDay", "DepTimeBlk", "ArrTimeBlk",
        "CRSElapsedTime", "Distance", "DistanceGroup", "DistanceBand"]
actual = ["DepTime", "DepDelay", "DepDelayMinutes", "DepDel15", "TaxiOut", "TaxiIn", "ArrTime", "ArrDelay",
          "ArrDelayMinutes", "ArrDel15", "ActualElapsedTime", "AirTime"] + cause_cols

clean.select(keep + actual + ["Delayed"]).write.mode("overwrite").parquet(str(PROCESSED / "flights_clean.parquet"))
enriched.select(keep + actual + ["Cancelled", "CancellationCode", "CancellationReason", "Diverted", "FlightStatus"]) \
    .write.mode("overwrite").parquet(str(PROCESSED / "flights_enriched.parquet"))
cancelled.write.mode("overwrite").parquet(str(PROCESSED / "flights_cancelled.parquet"))
diverted.write.mode("overwrite").parquet(str(PROCESSED / "flights_diverted.parquet"))
print("Saved:", sorted(p.name for p in PROCESSED.iterdir()))

# %%
spark.stop()
