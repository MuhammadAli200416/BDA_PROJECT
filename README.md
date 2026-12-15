# Flight Delay Analysis and Prediction Using Apache Spark

5,000-flight random sample of the BTS On-Time data for **January 2024** (the proposal says January 2025; the team's data is the 2024 file, so holidays are Jan 1 and Jan 15, 2024). Spark 3.5.9 in local mode, no Hadoop.

## Run order (Jupyter, from `notebooks/`)

| Notebook | Module | Output |
|---|---|---|
| `01_ingestion_preprocessing.ipynb` | 1: load, sample, Parquet, lookups, cleaning, features | `data/processed/*.parquet`, `data/lookups/airlines.csv`, `airports.csv` |
| `02_spark_sql_analytics.ipynb` | 2: delay and delay-cause analysis (Spark SQL) | `outputs/analytics/*.csv`, `outputs/figures/*.png` |
| `03_mllib_delay_prediction.ipynb` | 3: LR, RF, GBT with CV, class weights, date split | `outputs/ml/*.csv`, `models/best_delay_model` |
| `04_spark_vs_pandas_benchmark.ipynb` | 2: Spark vs pandas / scikit-learn at 5k | `outputs/benchmark_*.csv` |
| `05_powerbi_export.ipynb` | 4: star schema for Power BI | `powerbi/*.csv` + `powerbi/POWERBI_GUIDE.md` |
| `python tools/build_pbip.py` | 4: Power BI Project (model, measures, 5 pages) | `powerbi/BDA_Dashboard/BDA_Dashboard.pbip` |

Each `.ipynb` has a matching `.py` source with the same cells. Shared paths and the Spark session are in `common.py`.
Module 1 takes about 8 minutes (it reads and sorts the full 547k-row month to sample); the ML notebook about 8 minutes.

## Data sources
* `data/flights_2024_01.csv`: BTS On-Time Performance, January 2024 (empty columns removed).
* Airline names: BTS carrier codes. Airport ID, code, city and state: from the BTS file itself (the transtats lookup download is blocked from this network).
* Airport coordinates: OurAirports public dataset (`data/lookups/ourairports_airports.csv`), matched on IATA code (PBI via ICAO).

## Getting the data (not in the repo)
* `data/flights_2024_01.csv`: download the January 2024 "Reporting Carrier On-Time Performance (1987-present)" file from BTS TranStats, and drop its empty columns.
* `data/lookups/ourairports_airports.csv`: https://davidmegginson.github.io/ourairports-data/airports.csv
* `data/processed/` and `models/` are created by the notebooks.

## Key results (seed 42)
* Cleaning: 5,000 sampled → 188 cancelled, 22 diverted separated → 4,790 completed flights; no duplicates or invalid times were found in this sample.
* 22.7% of completed flights arrived 15+ min late; 3.8% of flights were cancelled. Worst airline JetBlue (30.5%), best Allegiant (14.7%); worst origin airport MIA (36.3%, 30+ departures); worst day Friday; evenings worst. Late-arriving aircraft causes 38.7% of delay minutes, carrier 35.7%.
* Models (test = Jan 25-31): test AUC 0.51-0.56 vs 0.69-0.71 in cross-validation. The training weeks contain the mid-January winter storms while the test week was calm (13.5% delayed), so the date split is hard; a random split gives AUC 0.71-0.75. Origin/destination delay rates and departure hour are the top features.
* Benchmark: pandas/scikit-learn is 12-26x faster at 5k rows with identical cleaning and aggregation results; Spark pays off at scale.
