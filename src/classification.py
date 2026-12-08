from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_auc_score
)

PROJECT_DIR = Path(
    r"C:\Users\patil\Documents\Gene-Expression-Analysis-main"
)
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TABLE_DIR = PROJECT_DIR / "results" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

expr = pd.read_csv(
    PROCESSED_DIR / "expression_log2.csv", index_col=0
)
samples = pd.read_csv(
    PROCESSED_DIR / "sample_metadata.csv", dtype={"patient": str}
)
assert list(expr.columns) == list(samples["sample"])
assert expr.notna().all().all(), "Expression matrix has missing values"

X = expr.T.values
y = (samples["group"] == "Tumor").astype(int).values
groups = samples["patient"].values

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("select", SelectKBest(f_classif, k=50)),
    ("clf", LogisticRegression(max_iter=1000)),
])

cv = LeaveOneGroupOut()
proba = cross_val_predict(
    pipe, X, y, groups=groups, cv=cv, method="predict_proba"
)[:, 1]
pred = (proba >= 0.5).astype(int)

print("Samples:", len(y), "| Patients (CV folds):", len(set(groups)))
print("Accuracy:", round(accuracy_score(y, pred), 3))
print("ROC AUC (pooled out-of-fold):", round(roc_auc_score(y, proba), 3))
print("\nConfusion matrix (rows = true, cols = predicted):")
print("          Normal  Tumor")
cm = confusion_matrix(y, pred)
print("Normal   ", cm[0])
print("Tumor    ", cm[1])

# Sensitivity and specificity
tn, fp, fn, tp = cm.ravel()
print("Sensitivity:", round(tp / (tp + fn), 3))
print("Specificity:", round(tn / (tn + fp), 3))

# Save predictions
out = samples[["sample", "title", "group", "patient"]].copy()
out["tumor_probability"] = proba.round(3)
out["predicted"] = np.where(pred == 1, "Tumor", "Normal")
out.to_csv(TABLE_DIR / "classification_predictions.csv", index=False)
print("\nSaved:", TABLE_DIR / "classification_predictions.csv")

# Gene selection stability across folds
counts = Counter()
for train, _ in cv.split(X, y, groups):
    pipe.fit(X[train], y[train])
    mask = pipe.named_steps["select"].get_support()
    counts.update(expr.index[mask])

freq = pd.Series(counts, name="folds_selected").sort_values(ascending=False)
freq.to_csv(TABLE_DIR / "gene_selection_frequency.csv")
print("\nTop 20 most consistently selected genes (out of",
      len(set(groups)), "folds):")
print(freq.head(20))
print("Saved:", TABLE_DIR / "gene_selection_frequency.csv")