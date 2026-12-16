"""Generate the Power BI Project (PBIP: TMDL semantic model + PBIR report) for the dashboard.

Run from the project root after notebooks/05_powerbi_export.ipynb:
    python tools/build_pbip.py
Output: powerbi/BDA_Dashboard/BDA_Dashboard.pbip (+ .SemanticModel and .Report folders).
"""
import json
import shutil
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "powerbi"
OUT = CSV_DIR / "BDA_Dashboard"
NAME = "BDA_Dashboard"
DEFAULT_FOLDER = str(CSV_DIR) + "\\"
NS = uuid.UUID("6f0c1a52-6b1e-4d8e-9a43-1f2b9c7d0e11")
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric"


def tag(*parts):
    return str(uuid.uuid5(NS, "/".join(parts)))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 without BOM, CRLF line endings (as Power BI Desktop writes them)
    path.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))


def write_json(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# Semantic model
# --------------------------------------------------------------------------------------
TABLES = ["fact_flights", "fact_delay_causes", "dim_airline", "dim_airport", "dim_date",
          "agg_heatmap_day_hour", "agg_delay_causes", "ml_model_metrics", "ml_feature_importance",
          "ml_test_predictions", "benchmark_runtime", "benchmark_model_scores", "cleaning_row_counts"]
DATE_COLS = {"FlightDate"}
TEXT_FORCE = {"Flight_Number_Reporting_Airline", "AirportID"}
COLUMN_EXTRA = {
    ("dim_airport", "Latitude"): ["dataCategory: Latitude"],
    ("dim_airport", "Longitude"): ["dataCategory: Longitude"],
    ("dim_airport", "CityName"): ["dataCategory: City"],
    ("dim_airport", "StateName"): ["dataCategory: StateOrProvince"],
    ("dim_date", "DayName"): ["sortByColumn: DayOfWeek"],
    ("agg_heatmap_day_hour", "DayName"): ["sortByColumn: DayOfWeek"],
}

MEASURES = {
    "fact_flights": [
        ("Flights", "COUNTROWS(fact_flights)", "#,0"),
        ("Completed Flights", 'CALCULATE([Flights], fact_flights[FlightStatus] = "Completed")', "#,0"),
        ("Delayed Flights", "CALCULATE([Flights], fact_flights[Delayed] = 1)", "#,0"),
        ("Delay Rate %", "DIVIDE([Delayed Flights], [Completed Flights])", "0.0%"),
        ("Avg Arrival Delay (min)",
         'CALCULATE(AVERAGE(fact_flights[ArrDelay]), fact_flights[FlightStatus] = "Completed")', "0.0"),
        ("Cancelled Flights", 'CALCULATE([Flights], fact_flights[FlightStatus] = "Cancelled")', "#,0"),
        ("Cancellation Rate %", "DIVIDE([Cancelled Flights], [Flights])", "0.0%"),
        ("Delay Rate % (30+ flights)", "IF([Completed Flights] >= 30, [Delay Rate %])", "0.0%"),
        ("Delay Rate % (8+ flights)", "IF([Completed Flights] >= 8, [Delay Rate %])", "0.0%"),
    ],
    "fact_delay_causes": [
        ("Total Delay Minutes", "SUM(fact_delay_causes[DelayMinutes])", "#,0"),
    ],
}

RELATIONSHIPS = [
    ("fact_flights", "Reporting_Airline", "dim_airline", "Reporting_Airline", True),
    ("fact_flights", "Origin", "dim_airport", "AirportCode", True),
    ("fact_flights", "Dest", "dim_airport", "AirportCode", False),
    ("fact_flights", "FlightDate", "dim_date", "FlightDate", True),
    ("fact_delay_causes", "FlightKey", "fact_flights", "FlightKey", True),
]


def column_types(table):
    df = pd.read_csv(CSV_DIR / f"{table}.csv")
    types = {}
    for c in df.columns:
        if c in DATE_COLS:
            types[c] = ("dateTime", "type date", "yyyy-mm-dd")
        elif c in TEXT_FORCE or not pd.api.types.is_numeric_dtype(df[c]):
            types[c] = ("string", "type text", None)
        elif pd.api.types.is_integer_dtype(df[c]):
            types[c] = ("int64", "Int64.Type", "0")
        else:
            types[c] = ("double", "type number", None)
    return df, types


def table_tmdl(table):
    df, types = column_types(table)
    lines = [f"table {table}", f"\tlineageTag: {tag(table)}", ""]
    for name, expr, fmt in MEASURES.get(table, []):
        q = f"'{name}'" if any(ch in name for ch in " %()+") else name
        lines += [f"\tmeasure {q} = {expr}", f"\t\tformatString: {fmt}", f"\t\tlineageTag: {tag(table, 'm', name)}", ""]
    for c, (dtype, _, fmt) in types.items():
        numeric = dtype in ("int64", "double")
        summarize = "none" if (not numeric or c.endswith(("Key", "Hour", "OfWeek", "OfMonth")) or c.startswith("Is")
                               or c in ("CRSDepTime", "CRSArrTime", "Latitude", "Longitude")) else "sum"
        lines += [f"\tcolumn {c}", f"\t\tdataType: {dtype}"]
        if fmt:
            lines.append(f"\t\tformatString: {fmt}")
        lines += [f"\t\tlineageTag: {tag(table, c)}", f"\t\tsummarizeBy: {summarize}", f"\t\tsourceColumn: {c}"]
        lines += [f"\t\t{x}" for x in COLUMN_EXTRA.get((table, c), [])]
        lines += ["", "\t\tannotation SummarizationSetBy = Automatic", ""]
    type_list = ", ".join(f'{{"{c}", {m}}}' for c, (_, m, _) in types.items())
    m = [
        "let",
        f'    Source = Csv.Document(File.Contents(DataFolder & "{table}.csv"), [Delimiter = ",", Columns = {len(types)}, Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),',
        "    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),",
        f'    Typed = Table.TransformColumnTypes(Promoted, {{{type_list}}}, "en-US")',
        "in",
        "    Typed",
    ]
    lines += [f"\tpartition {table} = m", "\t\tmode: import", "\t\tsource ="]
    lines += ["\t\t\t\t" + x for x in m]
    lines += ["", "\tannotation PBI_ResultType = Table", ""]
    return "\n".join(lines), df


def build_model():
    sm = OUT / f"{NAME}.SemanticModel"
    d = sm / "definition"
    write_json(sm / "definition.pbism", {
        "$schema": f"{SCHEMA}/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.0", "settings": {}})
    write(d / "database.tmdl", "database\n\tcompatibilityLevel: 1567\n\n")
    model = ["model Model", "\tculture: en-US", "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
             "\tsourceQueryCulture: en-US", "\tdataAccessOptions", "\t\tlegacyRedirects", "\t\treturnErrorValuesAsNull", "",
             f"\tannotation PBI_QueryOrder = {json.dumps(['DataFolder'] + TABLES)}", "",
             "\tannotation __PBI_TimeIntelligenceEnabled = 0", ""]
    model += [f"ref table {t}" for t in TABLES] + [""]
    write(d / "model.tmdl", "\n".join(model))
    write(d / "expressions.tmdl", "\n".join([
        f'expression DataFolder = "{DEFAULT_FOLDER}" meta [IsParameterQuery = true, Type = "Text", IsParameterQueryRequired = true]',
        f"\tlineageTag: {tag('DataFolder')}", "",
        "\tannotation PBI_ResultType = Text", ""]))
    frames = {}
    for t in TABLES:
        text, frames[t] = table_tmdl(t)
        write(d / "tables" / f"{t}.tmdl", text)
    rel = []
    for ft, fc, tt, tc, active in RELATIONSHIPS:
        assert frames[tt][tc].is_unique, f"{tt}.{tc} is not unique"
        rel += [f"relationship {tag('rel', ft, fc, tt, tc)}"]
        if not active:
            rel += ["\tisActive: false"]
        rel += [f"\tfromColumn: {ft}.{fc}", f"\ttoColumn: {tt}.{tc}", ""]
    write(d / "relationships.tmdl", "\n".join(rel))


# --------------------------------------------------------------------------------------
# Report (PBIR)
# --------------------------------------------------------------------------------------
def col(t, c):
    return {"Column": {"Expression": {"SourceRef": {"Entity": t}}, "Property": c}}


def meas(t, m):
    return {"Measure": {"Expression": {"SourceRef": {"Entity": t}}, "Property": m}}


def agg(t, c, fn=0):  # 0 = Sum
    return {"Aggregation": {"Expression": col(t, c), "Function": fn}}


def proj(field):
    if "Aggregation" in field:
        inner = field["Aggregation"]["Expression"]["Column"]
        fn = {0: "Sum", 1: "Avg"}[field["Aggregation"]["Function"]]
        ref = f"{fn}({inner['Expression']['SourceRef']['Entity']}.{inner['Property']})"
    else:
        k = next(iter(field))
        ref = f"{field[k]['Expression']['SourceRef']['Entity']}.{field[k]['Property']}"
    return {"field": field, "queryRef": ref, "nativeQueryRef": ref.split(".", 1)[1].rstrip(")")}


def lit(v):
    if isinstance(v, bool):
        s = "true" if v else "false"
    elif isinstance(v, (int, float)):
        s = f"{v}D"
    else:
        s = "'" + str(v).replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": s}}}


def visual(name, vtype, x, y, w, h, roles, title=None, sort=None, objects=None, z=0):
    v = {"visualType": vtype, "query": {"queryState": {r: {"projections": [proj(f) for f in fs]} for r, fs in roles.items()}},
         "drillFilterOtherVisuals": True}
    if sort:
        field, direction = sort
        v["query"]["sortDefinition"] = {"sort": [{"field": field, "direction": direction}], "isDefaultSort": False}
    if vtype == "tableEx":  # totals row would add up unrelated rows (rates, counts per step)
        objects = {**(objects or {}), "total": [{"properties": {"totals": lit(False)}}]}
    if objects:
        v["objects"] = objects
    if title:
        v["visualContainerObjects"] = {"title": [{"properties": {"show": lit(True), "text": lit(title)}}]}
    return {"$schema": f"{SCHEMA}/item/report/definition/visualContainer/2.4.0/schema.json",
            "name": name, "position": {"x": x, "y": y, "z": z, "width": w, "height": h, "tabOrder": z},
            "visual": v}


F = "fact_flights"


def heat_objects():
    gradient = {"FillRule": {
        "Input": meas(F, "Delay Rate %"),
        "FillRule": {"linearGradient2": {
            "min": {"color": {"Literal": {"Value": "'#FFF5F0'"}}},
            "max": {"color": {"Literal": {"Value": "'#C0392B'"}}},
            "nullColoringStrategy": {"strategy": {"Literal": {"Value": "'asZero'"}}}}}}}
    return {"values": [{"properties": {"backColor": {"solid": {"color": {"expr": gradient}}}},
                        "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                                     "metadata": f"{F}.Delay Rate %"}}]}


def slicers(prefix):
    return [
        visual(f"{prefix}SlAir", "slicer", 20, 70, 300, 200, {"Values": [col("dim_airline", "AirlineName")]}, "Airline", z=1000),
        visual(f"{prefix}SlApt", "slicer", 20, 290, 300, 200, {"Values": [col("dim_airport", "AirportCode")]}, "Origin airport", z=1001),
        visual(f"{prefix}SlDate", "slicer", 20, 510, 300, 130, {"Values": [col("dim_date", "FlightDate")]}, "Flight date", z=1002),
    ]


def pages():
    p = {}
    p["Overview"] = slicers("ov") + [
        visual("ovCard1", "card", 340, 20, 225, 110, {"Values": [meas(F, "Flights")]}, "Flights", z=1),
        visual("ovCard2", "card", 575, 20, 225, 110, {"Values": [meas(F, "Delay Rate %")]}, "Delay rate (15+ min)", z=2),
        visual("ovCard3", "card", 810, 20, 225, 110, {"Values": [meas(F, "Avg Arrival Delay (min)")]}, "Avg arrival delay (min)", z=3),
        visual("ovCard4", "card", 1045, 20, 215, 110, {"Values": [meas(F, "Cancellation Rate %")]}, "Cancellation rate", z=4),
        visual("ovLine", "lineChart", 340, 145, 920, 270, {"Category": [col("dim_date", "FlightDate")], "Y": [meas(F, "Delay Rate %")]},
               "Daily delay rate, January 2024 (holidays: Jan 1, Jan 15)", z=5),
        visual("ovBar", "clusteredBarChart", 340, 425, 920, 280, {"Category": [col("dim_airline", "AirlineName")], "Y": [meas(F, "Delay Rate %")]},
               "Delay rate by airline", sort=(meas(F, "Delay Rate %"), "Descending"), z=6),
    ]
    p["When and where"] = slicers("ww") + [
        visual("wwHeat", "pivotTable", 340, 20, 920, 250,
               {"Rows": [col("dim_date", "DayName")], "Columns": [col(F, "DepHour")], "Values": [meas(F, "Delay Rate %")]},
               "Delay heatmap: day of week x scheduled departure hour", objects=heat_objects(), z=1),
        visual("wwMap", "map", 340, 280, 450, 430,
               {"Category": [col("dim_airport", "AirportCode")], "X": [agg("dim_airport", "Longitude", 1)],
                "Y": [agg("dim_airport", "Latitude", 1)], "Size": [meas(F, "Flights")], "Tooltips": [meas(F, "Delay Rate %")]},
               "Airports (bubble size = sampled departures)", z=2),
        visual("wwApt", "clusteredBarChart", 800, 280, 460, 230,
               {"Category": [col("dim_airport", "AirportCode")], "Y": [meas(F, "Delay Rate % (30+ flights)")]},
               "Most delayed origin airports (30+ departures)", sort=(meas(F, "Delay Rate % (30+ flights)"), "Descending"), z=3),
        visual("wwRoute", "tableEx", 800, 520, 460, 190,
               {"Values": [col(F, "Route"), meas(F, "Completed Flights"), meas(F, "Delay Rate % (8+ flights)")]},
               "Routes with 8+ flights", sort=(meas(F, "Delay Rate % (8+ flights)"), "Descending"), z=4),
    ]
    p["Delay causes"] = slicers("dc") + [
        visual("dcDonut", "donutChart", 340, 20, 450, 330,
               {"Category": [col("fact_delay_causes", "Cause")], "Y": [meas("fact_delay_causes", "Total Delay Minutes")]},
               "Share of delay minutes by cause", z=1),
        visual("dcCanc", "donutChart", 810, 20, 450, 330,
               {"Category": [col(F, "CancellationReason")], "Y": [meas(F, "Cancelled Flights")]},
               "Cancellations by reason", z=2),
        visual("dcStack", "hundredPercentStackedBarChart", 340, 360, 920, 350,
               {"Category": [col("dim_airline", "AirlineName")], "Series": [col("fact_delay_causes", "Cause")],
                "Y": [meas("fact_delay_causes", "Total Delay Minutes")]},
               "Delay causes by airline", z=3),
    ]
    mm = "ml_model_metrics"
    p["Model results"] = [
        visual("mlBars", "clusteredColumnChart", 20, 20, 760, 330,
               {"Category": [col(mm, "model")], "Y": [agg(mm, c) for c in ["accuracy", "precision", "recall", "f1", "auc"]]},
               "Test-week metrics (Jan 25-31)", z=1),
        visual("mlSl", "slicer", 800, 20, 460, 120, {"Values": [col("ml_feature_importance", "model")]}, "Model", z=2),
        visual("mlFi", "clusteredBarChart", 800, 150, 460, 560,
               {"Category": [col("ml_feature_importance", "feature")], "Y": [agg("ml_feature_importance", "importance_norm")]},
               "Feature importance", sort=(agg("ml_feature_importance", "importance_norm"), "Descending"), z=3),
        visual("mlTable", "tableEx", 20, 360, 760, 350,
               {"Values": [col(mm, "model"), agg(mm, "tp"), agg(mm, "fp"), agg(mm, "tn"), agg(mm, "fn"),
                           agg(mm, "cv_auc"), agg(mm, "train_seconds"), col(mm, "best_params")]},
               "Confusion counts, cross-validation AUC and tuned parameters", z=4),
    ]
    br = "benchmark_runtime"
    p["Spark vs pandas"] = [
        visual("bmBar", "clusteredBarChart", 20, 20, 760, 350,
               {"Category": [col(br, "task")], "Y": [agg(br, "pandas_s"), agg(br, "spark_s")]},
               "Median runtime in seconds, 5,000 flights", z=1),
        visual("bmX", "tableEx", 800, 20, 460, 350,
               {"Values": [col(br, "task"), agg(br, "spark_slower_x")]}, "How many times slower Spark is at 5k", z=2),
        visual("bmScores", "tableEx", 20, 390, 500, 200,
               {"Values": [col("benchmark_model_scores", "stack"), agg("benchmark_model_scores", "auc"),
                           agg("benchmark_model_scores", "f1")]}, "Same Random Forest in both stacks", z=3),
        visual("bmClean", "tableEx", 540, 390, 720, 320,
               {"Values": [col("cleaning_row_counts", "step"), agg("cleaning_row_counts", "rows")]}, "Cleaning: row counts", z=4),
    ]
    return p


def build_report():
    rp = OUT / f"{NAME}.Report"
    d = rp / "definition"
    write_json(rp / "definition.pbir", {
        "$schema": f"{SCHEMA}/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
    write_json(d / "version.json", {"$schema": f"{SCHEMA}/item/report/definition/versionMetadata/1.0.0/schema.json",
                                    "version": "2.0.0"})
    write_json(d / "report.json", {"$schema": f"{SCHEMA}/item/report/definition/report/3.0.0/schema.json",
                                   "themeCollection": {}, "settings": {"useStylableVisualContainerHeader": True}})
    order = []
    for i, (display, visuals) in enumerate(pages().items()):
        pid = f"page{i + 1}"
        order.append(pid)
        write_json(d / "pages" / pid / "page.json", {
            "$schema": f"{SCHEMA}/item/report/definition/page/2.0.0/schema.json",
            "name": pid, "displayName": display, "displayOption": "FitToPage", "height": 720, "width": 1280})
        for v in visuals:
            write_json(d / "pages" / pid / "visuals" / v["name"] / "visual.json", v)
    write_json(d / "pages" / "pages.json", {"$schema": f"{SCHEMA}/item/report/definition/pagesMetadata/1.0.0/schema.json",
                                            "pageOrder": order, "activePageName": order[0]})


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    build_model()
    build_report()
    write_json(OUT / f"{NAME}.pbip", {
        "$schema": f"{SCHEMA}/pbip/pbipProperties/1.0.0/schema.json", "version": "1.0",
        "artifacts": [{"report": {"path": f"{NAME}.Report"}}], "settings": {"enableAutoRecovery": True}})
    write(OUT / ".gitignore", "**/.pbi/localSettings.json\n**/.pbi/cache.abf\n")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
