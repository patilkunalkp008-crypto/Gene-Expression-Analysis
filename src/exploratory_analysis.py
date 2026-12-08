from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(
    r"C:\Users\patil\Documents\Gene-Expression-Analysis-main"
)
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

expr = pd.read_csv(
    PROCESSED_DIR / "expression_log2.csv", index_col=0
)
samples = pd.read_csv(
    PROCESSED_DIR / "sample_metadata.csv", dtype={"patient": str}
)
samples["label"] = samples["title"].str.split().str[0]

COLORS = {"Tumor": "tab:red", "Normal": "tab:blue"}


# ==================================
# 1. BOXPLOT OF EACH SAMPLE
# ==================================

order = samples.sort_values(["group", "label"])
data = [expr[s].values for s in order["sample"]]

fig, ax = plt.subplots(figsize=(10, 5))
bp = ax.boxplot(data, patch_artist=True, showfliers=False)

for patch, g in zip(bp["boxes"], order["group"]):
    patch.set_facecolor(COLORS[g])
    patch.set_alpha(0.6)

ax.set_xticklabels(order["label"], rotation=45)
ax.set_ylabel("log2 expression")
ax.set_title("Expression distribution per sample")
ax.legend(
    handles=[
        plt.Rectangle((0, 0), 1, 1, color=COLORS[g], alpha=0.6)
        for g in COLORS
    ],
    labels=list(COLORS.keys())
)
plt.tight_layout()
plt.savefig(FIG_DIR / "sample_boxplot.png", dpi=300)
print("Saved:", FIG_DIR / "sample_boxplot.png")
plt.show()
plt.close()


# ==================================
# 2. PCA PLOT
# ==================================

X = expr.T.values
Xc = X - X.mean(axis=0)

U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
pcs = U * S
var_explained = (S * 2) / (S * 2).sum() * 100

print("\nVariance explained:")
print("PC1:", round(var_explained[0], 1), "%")
print("PC2:", round(var_explained[1], 1), "%")

fig, ax = plt.subplots(figsize=(7, 6))

for g, color in COLORS.items():
    idx = (samples["group"] == g).values
    ax.scatter(
        pcs[idx, 0], pcs[idx, 1],
        c=color, label=g, s=70, alpha=0.8
    )

for i, label in enumerate(samples["label"]):
    ax.annotate(
        label, (pcs[i, 0], pcs[i, 1]),
        fontsize=8, xytext=(4, 4),
        textcoords="offset points"
    )

ax.set_xlabel(f"PC1 ({var_explained[0]:.1f}%)")
ax.set_ylabel(f"PC2 ({var_explained[1]:.1f}%)")
ax.set_title("PCA of samples")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "pca_plot.png", dpi=300)
print("Saved:", FIG_DIR / "pca_plot.png")
plt.show()
plt.close()