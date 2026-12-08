from pathlib import Path
import gzip
import io
import numpy as np
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\patil\Documents\Gene-Expression-Analysis-main"
)
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(exist_ok=True)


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


meta, expr = read_series_matrix(
    DATA_DIR / "GSE781-GPL97_series_matrix.txt.gz"
)

samples = pd.DataFrame({
    "sample": meta["!Sample_geo_accession"],
    "title": meta["!Sample_title"],
    "source": meta["!Sample_source_name_ch1"],
})

# Group from SOURCE name (titles can be misleading)
samples["group"] = np.where(
    samples["source"].str.lower().str.contains("normal"),
    "Normal",
    "Tumor"
)

# Patient ID: title like N035 / C035 -> "035"
first_word = samples["title"].str.split().str[0]
samples["patient"] = first_word.str[1:]

# Cross-check: title letter (N/C) vs group from source
letter_group = np.where(first_word.str[0] == "N", "Normal", "Tumor")
mismatch = (letter_group != samples["group"]).sum()

# Pairs: patients having both Normal and Tumor
groups_per_patient = samples.groupby("patient")["group"].nunique()
paired_patients = groups_per_patient[groups_per_patient == 2].index
samples["paired"] = samples["patient"].isin(paired_patients)

# Column order must match
assert list(expr.columns) == list(samples["sample"]), "Order mismatch!"

print("\n=== GROUPS ===")
print(samples["group"].value_counts())
print("Title/source mismatches:", int(mismatch))

print("\n=== PAIRS ===")
print("Paired patients:", sorted(paired_patients))
unpaired = samples[~samples["paired"]]
print("Unpaired samples:", list(unpaired["title"].str.split().str[0]))

print("\n=== PROBES ===")
print("Duplicate probe IDs:", int(expr.index.duplicated().sum()))
print("Missing values:", int(expr.isna().sum().sum()))

# log2 transform (+1 avoids log of zero)
expr_log2 = np.log2(expr + 1)

print("\n=== LOG2 VALUE RANGE ===")
print("Min:", round(float(expr_log2.min().min()), 2))
print("Median:", round(float(expr_log2.stack().median()), 2))
print("Max:", round(float(expr_log2.max().max()), 2))

samples.to_csv(PROCESSED_DIR / "sample_metadata.csv", index=False)
expr_log2.to_csv(PROCESSED_DIR / "expression_log2.csv")

print("\nSaved to:", PROCESSED_DIR)