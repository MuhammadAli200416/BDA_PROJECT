# Power BI dashboard guide

All files in this folder are produced by `notebooks/05_powerbi_export.ipynb`. Re-run that notebook after changing any earlier module.

## 1. Load the data

Home → Get data → Text/CSV, and load every CSV in this folder. In Power Query check that:

* `FlightDate` columns are type **Date**.
* `Latitude` / `Longitude` in `dim_airport` are **Decimal number**, with Data category set to Latitude / Longitude (Column tools).
* `Delayed`, `DepDelay`, `ArrDelay` and the delay-cause columns are numbers (blank for cancelled flights is expected).

## 2. Relationships (Model view)

| From (many) | To (one) | Notes |
|---|---|---|
| `fact_flights[Reporting_Airline]` | `dim_airline[Reporting_Airline]` | |
| `fact_flights[Origin]` | `dim_airport[AirportCode]` | active |
| `fact_flights[Dest]` | `dim_airport[AirportCode]` | inactive (use `USERELATIONSHIP` when needed) |
| `fact_flights[FlightDate]` | `dim_date[FlightDate]` | |
| `fact_delay_causes[FlightKey]` | `fact_flights[FlightKey]` | single direction, fact_flights filters causes |

The `agg_*`, `ml_*`, `benchmark_*` and `cleaning_row_counts` tables stand alone (no relationships).

## 3. Measures (DAX, on `fact_flights`)

```
Flights = COUNTROWS(fact_flights)
Completed Flights = CALCULATE([Flights], fact_flights[FlightStatus] = "Completed")
Delayed Flights = CALCULATE([Flights], fact_flights[Delayed] = 1)
Delay Rate % = DIVIDE([Delayed Flights], [Completed Flights])
Avg Arrival Delay (min) = CALCULATE(AVERAGE(fact_flights[ArrDelay]), fact_flights[FlightStatus] = "Completed")
Cancelled Flights = CALCULATE([Flights], fact_flights[FlightStatus] = "Cancelled")
Cancellation Rate % = DIVIDE([Cancelled Flights], [Flights])
Total Delay Minutes = SUM(fact_delay_causes[DelayMinutes])
```

Format the two rate measures as Percentage.

## 4. Pages and visuals

**Page 1: Overview**
* Cards: Flights, Delay Rate %, Avg Arrival Delay (min), Cancellation Rate %.
* Slicers: `dim_airline[AirlineName]`, `dim_airport[AirportCode]` (origin), `dim_date[FlightDate]` (between).
* Line chart: `dim_date[FlightDate]` × Delay Rate % (holidays visible via a `dim_date[Holiday]` tooltip).
* Clustered bar: `dim_airline[AirlineName]` × Delay Rate %, sorted descending (worst airlines).

**Page 2: When and where**
* Delay heatmap: Matrix with rows `dim_date[DayName]` (sort by `DayOfWeek`), columns `fact_flights[DepHour]`, values Delay Rate %; turn on conditional formatting → Background color.
* Airport map: Map (or Azure Map) with Latitude/Longitude from `dim_airport`, bubble size = Flights, color/tooltip = Delay Rate %.
* Bar: `dim_airport[AirportCode]` × Delay Rate % with a visual-level filter Flights ≥ 30 (worst airports).
* Table: `fact_flights[Route]`, Flights, Delay Rate %, filtered to Flights ≥ 8.

**Page 3: Delay causes**
* Donut: `fact_delay_causes[Cause]` × Total Delay Minutes.
* 100% stacked bar: `dim_airline[AirlineName]` × Total Delay Minutes, legend `Cause`.
* Donut: `fact_flights[CancellationReason]` × Cancelled Flights.

**Page 4: Model results**
* Clustered column: `ml_model_metrics` (model × accuracy, precision, recall, f1, auc).
* Bar: `ml_feature_importance` (feature × importance_norm), with a slicer on `model`, Top N = 10.
* Table: `ml_model_metrics` confusion counts (tp, fp, tn, fn) and best_params.
* Optional: `ml_test_predictions` matrix of `Delayed` vs `Predicted` with a model slicer.

**Page 5: Spark vs pandas**
* Clustered bar: `benchmark_runtime` task × pandas_s, spark_s.
* Table: `benchmark_model_scores`, and `cleaning_row_counts` for the data-cleaning story.

Set Edit interactions so the airline and airport slicers filter pages 1-3 only (the model and benchmark tables are global results).
