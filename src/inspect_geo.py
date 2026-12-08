
from pathlib import Path
import gzip
import io
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\patil\Documents\Gene-Expression-Analysis-main"
)
DATA_DIR = PROJECT_DIR / "data"


def read_series_matrix(path):
    meta = {}
    table_lines = []
    in_table = False

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_table = False
                continue
            if in_table:
                table_lines.append(line)
            elif line.startswith("!Sample_"):
                parts = line.split("\t")
                key = parts[0]
                values = [p.strip('"') for p in parts[1:]]
                if key not in meta:
                    meta[key] = values

    expr = pd.read_csv(
        io.StringIO("\n".join(table_lines)),
        sep="\t",
        index_col=0
    )
    return meta, expr


files = sorted(DATA_DIR.glob("GSE781-*_series_matrix.txt.gz"))

if not files:
    print("Error: series matrix files not found in", DATA_DIR)

for path in files:
    meta, expr = read_series_matrix(path)

    print("\n==============================")
    print("FILE:", path.name)
    print("==============================")
    print("Platform:", meta.get("!Sample_platform_id", ["?"])[0])
    print("Samples:", expr.shape[1])
    print("Probes:", expr.shape[0])
    print("Missing values:", int(expr.isna().sum().sum()))

    print("\n--- SAMPLES ---")
    accessions = meta.get("!Sample_geo_accession", [])
    titles = meta.get("!Sample_title", [])
    sources = meta.get("!Sample_source_name_ch1", [])
    for acc, title, src in zip(accessions, titles, sources):
        print(acc, "|", title, "|", src)

    print("\n--- VALUE RANGE ---")
    print("Min:", round(float(expr.min().min()), 2))
    print("Median:", round(float(expr.stack().median()), 2))
    print("Max:", round(float(expr.max().max()), 2))

    print("\n--- FIRST 5 PROBES ---")
    print(expr.head())