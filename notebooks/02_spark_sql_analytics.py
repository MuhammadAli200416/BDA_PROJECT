# %% [markdown]
# # Module 2a: Delay Analysis with Spark SQL
# Delays by airline, airport, route, day of week and time of day, plus the delay-cause breakdown.
# Works on the cleaned 5,000-flight sample from Module 1 (completed flights; cancellations from the enriched table).
# Small groups are noisy at this sample size, so airport and route rankings use a minimum flight count.

# %%
import sys
sys.path.insert(0, "..")
from common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import Image, display

spark = get_spark("Module 2 - Analytics")
spark.read.parquet(str(PROCESSED / "flights_clean.parquet")).createOrReplaceTempView("flights")
spark.read.parquet(str(PROCESSED / "flights_enriched.parquet")).createOrReplaceTempView("all_flights")
ANALYTICS = OUTPUTS / "analytics"
ANALYTICS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

def run(name, sql):
    df = spark.sql(sql)
    pdf = df.toPandas()
    pdf.to_csv(ANALYTICS / f"{name}.csv", index=False)
    return pdf

def save_fig(name):
    plt.tight_layout(); plt.savefig(FIGURES / f"{name}.png", dpi=120); plt.close()
    display(Image(filename=str(FIGURES / f"{name}.png")))

# %% [markdown]
# ## Overall KPIs

# %%
kpis = run("kpis", """
SELECT COUNT(*)                                        AS scheduled_flights,
       SUM(CASE WHEN FlightStatus='Completed' THEN 1 ELSE 0 END) AS completed,
       SUM(Cancelled)                                  AS cancelled,
       SUM(Diverted)                                   AS diverted,
       ROUND(100*AVG(CASE WHEN FlightStatus='Completed' THEN ArrDel15 END), 2) AS pct_delayed_15,
       ROUND(AVG(CASE WHEN FlightStatus='Completed' THEN ArrDelay END), 2)     AS avg_arr_delay_min,
       ROUND(100*AVG(Cancelled), 2)                    AS pct_cancelled
FROM all_flights""")
kpis

# %% [markdown]
# ## Delays by airline

# %%
by_airline = run("delay_by_airline", """
SELECT AirlineName, Reporting_Airline AS code, COUNT(*) AS flights,
       ROUND(100*AVG(Delayed), 1)                   AS pct_delayed,
       ROUND(AVG(ArrDelay), 1)                      AS avg_arr_delay,
       ROUND(AVG(CASE WHEN Delayed=1 THEN ArrDelay END), 1) AS avg_delay_when_late,
       ROUND(AVG(DepDelay), 1)                      AS avg_dep_delay
FROM flights GROUP BY AirlineName, Reporting_Airline
ORDER BY pct_delayed DESC""")
plt.figure(figsize=(9, 5))
sns.barplot(data=by_airline, y="AirlineName", x="pct_delayed", color="#4C72B0")
plt.xlabel("% of flights arriving 15+ min late"); plt.ylabel(""); plt.title("Delay rate by airline")
save_fig("delay_by_airline")
by_airline

# %% [markdown]
# ## Delays by airport (origin, at least 30 departures)

# %%
by_airport = run("delay_by_origin_airport", """
SELECT Origin, OriginAirportName, OriginCityName, OriginLat, OriginLon, COUNT(*) AS departures,
       ROUND(100*AVG(Delayed), 1) AS pct_delayed, ROUND(AVG(DepDelay), 1) AS avg_dep_delay,
       ROUND(AVG(TaxiOut), 1) AS avg_taxi_out
FROM flights GROUP BY Origin, OriginAirportName, OriginCityName, OriginLat, OriginLon
HAVING COUNT(*) >= 30 ORDER BY pct_delayed DESC""")
top = by_airport.head(15)
plt.figure(figsize=(9, 5.5))
sns.barplot(data=top, y="Origin", x="pct_delayed", color="#DD8452")
plt.xlabel("% delayed (origin airports with 30+ departures)"); plt.ylabel(""); plt.title("Most delayed origin airports")
save_fig("delay_by_airport")
by_airport.head(15)

# %%
dest_airport = run("delay_by_dest_airport", """
SELECT Dest, DestAirportName, COUNT(*) AS arrivals, ROUND(100*AVG(Delayed), 1) AS pct_delayed,
       ROUND(AVG(ArrDelay), 1) AS avg_arr_delay, ROUND(AVG(TaxiIn), 1) AS avg_taxi_in
FROM flights GROUP BY Dest, DestAirportName HAVING COUNT(*) >= 30 ORDER BY pct_delayed DESC""")
dest_airport.head(10)

# %% [markdown]
# ## Delays by route (at least 8 flights in the sample)

# %%
by_route = run("delay_by_route", """
SELECT Route, Origin, Dest, FIRST(Distance) AS distance, COUNT(*) AS flights,
       ROUND(100*AVG(Delayed), 1) AS pct_delayed, ROUND(AVG(ArrDelay), 1) AS avg_arr_delay
FROM flights GROUP BY Route, Origin, Dest HAVING COUNT(*) >= 8
ORDER BY pct_delayed DESC, flights DESC""")
by_route.head(15)

# %%
by_band = run("delay_by_distance_band", """
SELECT DistanceBand, COUNT(*) AS flights, ROUND(100*AVG(Delayed),1) AS pct_delayed, ROUND(AVG(ArrDelay),1) AS avg_arr_delay
FROM flights GROUP BY DistanceBand ORDER BY MIN(Distance)""")
by_band

# %% [markdown]
# ## Delays by day of week, day of month, holidays and time of day

# %%
by_dow = run("delay_by_day_of_week", """
SELECT DayOfWeek, DayName, COUNT(*) AS flights, ROUND(100*AVG(Delayed),1) AS pct_delayed, ROUND(AVG(ArrDelay),1) AS avg_arr_delay
FROM flights GROUP BY DayOfWeek, DayName ORDER BY DayOfWeek""")
by_date = run("delay_by_date", """
SELECT FlightDate, DayOfMonth, DayName, IsHoliday, COUNT(*) AS flights, ROUND(100*AVG(Delayed),1) AS pct_delayed,
       ROUND(AVG(ArrDelay),1) AS avg_arr_delay
FROM flights GROUP BY FlightDate, DayOfMonth, DayName, IsHoliday ORDER BY FlightDate""")
by_holiday = run("delay_by_holiday", """
SELECT CASE WHEN IsHoliday=1 THEN 'Holiday (Jan 1, Jan 15)' ELSE 'Other days' END AS day_type,
       COUNT(*) AS flights, ROUND(100*AVG(Delayed),1) AS pct_delayed, ROUND(AVG(ArrDelay),1) AS avg_arr_delay
FROM flights GROUP BY 1""")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=by_dow, x="DayName", y="pct_delayed", color="#55A868", ax=ax[0])
ax[0].set_title("Delay rate by day of week"); ax[0].set_xlabel(""); ax[0].set_ylabel("% delayed"); ax[0].tick_params(axis="x", rotation=30)
ax[1].plot(by_date["DayOfMonth"], by_date["pct_delayed"], marker="o")
for d in (1, 15):
    ax[1].axvline(d, color="red", ls="--", lw=1)
ax[1].set_title("Daily delay rate, January 2024 (red = holidays)"); ax[1].set_xlabel("Day of month"); ax[1].set_ylabel("% delayed")
save_fig("delay_by_day")
display(by_dow, by_holiday)

# %%
by_tod = run("delay_by_time_of_day", """
SELECT TimeOfDay, COUNT(*) AS flights, ROUND(100*AVG(Delayed),1) AS pct_delayed, ROUND(AVG(ArrDelay),1) AS avg_arr_delay
FROM flights GROUP BY TimeOfDay ORDER BY MIN(DepHour)""")
by_hour = run("delay_by_dep_hour", """
SELECT DepHour, COUNT(*) AS flights, ROUND(100*AVG(Delayed),1) AS pct_delayed, ROUND(AVG(ArrDelay),1) AS avg_arr_delay
FROM flights GROUP BY DepHour ORDER BY DepHour""")
heat = run("delay_heatmap_day_hour", """
SELECT DayOfWeek, DayName, DepHour, COUNT(*) AS flights, ROUND(100*AVG(Delayed),1) AS pct_delayed
FROM flights GROUP BY DayOfWeek, DayName, DepHour ORDER BY DayOfWeek, DepHour""")
pivot = heat.pivot(index="DayName", columns="DepHour", values="pct_delayed").reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
plt.figure(figsize=(14, 4.5))
sns.heatmap(pivot, cmap="Reds", cbar_kws={"label": "% delayed"})
plt.title("Delay rate by day of week and scheduled departure hour"); plt.xlabel("Scheduled departure hour"); plt.ylabel("")
save_fig("delay_heatmap")
by_tod

# %% [markdown]
# ## Delay-cause breakdown
# BTS assigns delay minutes to five causes for flights that arrive 15+ minutes late.

# %%
causes = run("delay_causes", """
SELECT stack(5,
   'Carrier',               SUM(CarrierDelay),
   'Weather',               SUM(WeatherDelay),
   'National Air System',   SUM(NASDelay),
   'Security',              SUM(SecurityDelay),
   'Late-arriving aircraft',SUM(LateAircraftDelay)) AS (cause, delay_minutes)
FROM flights""")
causes["share_pct"] = (100 * causes["delay_minutes"] / causes["delay_minutes"].sum()).round(1)
causes.to_csv(ANALYTICS / "delay_causes.csv", index=False)

causes_airline = run("delay_causes_by_airline", """
SELECT AirlineName, SUM(CarrierDelay) AS Carrier, SUM(WeatherDelay) AS Weather, SUM(NASDelay) AS NAS,
       SUM(SecurityDelay) AS Security, SUM(LateAircraftDelay) AS LateAircraft,
       SUM(CarrierDelay+WeatherDelay+NASDelay+SecurityDelay+LateAircraftDelay) AS total
FROM flights GROUP BY AirlineName ORDER BY total DESC""")
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].pie(causes["delay_minutes"], labels=[c if s >= 1 else "" for c, s in zip(causes["cause"], causes["share_pct"])],
          autopct=lambda v: f"{v:.1f}%" if v >= 1 else "", startangle=90)
ax[0].set_title("Share of total delay minutes by cause")
ca = causes_airline.set_index("AirlineName")[["Carrier", "Weather", "NAS", "Security", "LateAircraft"]]
ca.div(ca.sum(axis=1), axis=0).mul(100).plot(kind="barh", stacked=True, ax=ax[1], width=0.8)
ax[1].set_xlabel("% of airline's delay minutes"); ax[1].set_ylabel(""); ax[1].set_title("Delay causes by airline")
ax[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
save_fig("delay_causes")
causes

# %% [markdown]
# ## Cancellations

# %%
canc = run("cancellations_by_airline", """
SELECT AirlineName, COUNT(*) AS scheduled, SUM(Cancelled) AS cancelled, ROUND(100*AVG(Cancelled),2) AS pct_cancelled
FROM all_flights GROUP BY AirlineName ORDER BY pct_cancelled DESC""")
canc_reason = run("cancellation_reasons", """
SELECT CancellationReason, COUNT(*) AS cancelled FROM all_flights WHERE Cancelled=1
GROUP BY CancellationReason ORDER BY cancelled DESC""")
display(canc, canc_reason)

# %% [markdown]
# ## Key findings (sample of 5,000 flights, January 2024)
# The printed tables above hold the numbers; every table is also saved in `outputs/analytics/` for the report and dashboard.

# %%
print(f"Overall: {kpis.pct_delayed_15[0]}% of completed flights arrived 15+ min late; {kpis.pct_cancelled[0]}% were cancelled.")
print("Worst airline:", by_airline.iloc[0].AirlineName, f"({by_airline.iloc[0].pct_delayed}% delayed);",
      "best:", by_airline.iloc[-1].AirlineName, f"({by_airline.iloc[-1].pct_delayed}%)")
print("Most delayed origin airport (30+ deps):", by_airport.iloc[0].Origin, f"({by_airport.iloc[0].pct_delayed}%)")
print("Worst day:", by_dow.sort_values("pct_delayed").iloc[-1].DayName, "| worst time of day:",
      by_tod.sort_values("pct_delayed").iloc[-1].TimeOfDay)
print("Largest delay cause:", causes.sort_values("delay_minutes").iloc[-1].cause,
      f"({causes.sort_values('delay_minutes').iloc[-1].share_pct}% of delay minutes)")

# %%
spark.stop()
