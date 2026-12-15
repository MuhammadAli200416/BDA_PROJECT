"""Shared paths and Spark session helper for the BDA flight delay project."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW_CSV = DATA / "flights_2024_01.csv"
LOOKUPS = DATA / "lookups"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
POWERBI = ROOT / "powerbi"

SAMPLE_SIZE = 5000
SEED = 42
HOLIDAYS = ["2024-01-01", "2024-01-15"]  # New Year's Day, Martin Luther King Jr. Day
TEST_START = "2024-01-25"                # last week of January is the test set

import findspark
findspark.init()
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

for p in (LOOKUPS, PROCESSED, OUTPUTS, FIGURES, POWERBI):
    p.mkdir(parents=True, exist_ok=True)


def get_spark(app_name="BDA Flight Delay"):
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
