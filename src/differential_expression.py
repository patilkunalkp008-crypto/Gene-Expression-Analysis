from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

PROJECT_DIR = Path(
    r"C:\Users\patil\Documents\Gene-Expression-Analysis-main"
)
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "results" / "figures"
TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

FDR_CUTOFF = 0.05
LOG2FC_CUTOFF = 1.0

expr = pd.read_csv(
    PROCESSED_DIR / "expression_log2.csv", index_col=0
)
samples = pd.read_csv(
    PROCESSED_DIR / "sample_metadata.csv", dtype={"patient": str}
)
samples["label"] = samples["title"].str.split().str[0]
assert list(expr.columns) == list(samples["sample"])


def bh_fdr(p):
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


# ==================================
# 1. BUILD PAIRS
# ==================================

paired = samples[samples["paired"]]
patients = sorted(paired["patient"].unique())

tumor_cols = []
normal_cols = []
for p in patients:
    sub = paired[paired["patient"] == p]
    tumor_cols.append(sub[sub["group"] == "Tumor"]["sample"].iloc[0])
    normal_cols.append(sub[sub["group"] == "Normal"]["sample"].iloc[0])

print("Pairs used:", len(patients), "->", patients)


# ==================================
# 2. PAIRED T-TEST + FOLD CHANGE
# ==================================

T = expr[tumor_cols].values
N = expr[normal_cols].values

log2fc = (T - N).mean(axis=1)
t_stat, p_val = stats.ttest_rel(T, N, axis=1)
p_val = np.nan_to_num(p_val, nan=1.0)
fdr = bh_fdr(p_val)

res = pd.DataFrame({
    "probe": expr.index,
    "log2FC": log2fc,
    "t_stat": t_stat,
    "p_value": p_val,
    "FDR": fdr,
})

res["status"] = "Not significant"
sig = (res["FDR"] < FDR_CUTOFF) & (res["log2FC"].abs() >= LOG2FC_CUTOFF)
res.loc[sig & (res["log2FC"] > 0), "status"] = "Up in tumor"
res.loc[sig & (res["log2FC"] < 0), "status"] = "Down in tumor"

res = res.sort_values("p_value").reset_index(drop=True)
res.to_csv(TABLE_DIR / "differential_expression_results.csv", index=False)
res[res["status"] != "Not significant"].to_csv(
    TABLE_DIR / "significant_probes.csv", index=False
)

print("\nProbes tested:", len(res))
print(res["status"].value_counts())
print("\nTop 10 probes:")
print(res.head(10)[["probe", "log2FC", "p_value", "FDR"]].round(4))


# ==================================
# 3. VOLCANO PLOT
# ==================================

colors = {
    "Up in tumor": "tab:red",
    "Down in tumor": "tab:blue",
    "Not significant": "lightgray",
}

fig, ax = plt.subplots(figsize=(8, 6))
for status, color in colors.items():
    sub = res[res["status"] == status]
    ax.scatter(
        sub["log2FC"], -np.log10(sub["p_value"]),
        c=color, s=8, alpha=0.7, label=f"{status} ({len(sub)})"
    )
ax.axvline(LOG2FC_CUTOFF, color="k", ls="--", lw=0.8)
ax.axvline(-LOG2FC_CUTOFF, color="k", ls="--", lw=0.8)
ax.set_xlabel("log2 fold change (Tumor vs Normal)")
ax.set_ylabel("-log10(p-value)")
ax.set_title("Volcano plot (paired t-test, 7 pairs)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "volcano_plot.png", dpi=300)
plt.show()
plt.close()


# ==================================
# 4. HEATMAP OF TOP 50 PROBES
# ==================================

top = res.head(50)["probe"].tolist()
order = samples.sort_values(["group", "label"])
M = expr.loc[top, order["sample"]]
Z = M.sub(M.mean(axis=1), axis=0).div(M.std(axis=1), axis=0)

fig, ax = plt.subplots(figsize=(9, 10))
im = ax.imshow(
    Z.values, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5
)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(
    [f"{l}\n{g[0]}" for l, g in zip(order["label"], order["group"])],
    fontsize=7
)
ax.set_yticks(range(len(top)))
ax.set_yticklabels(top, fontsize=6)
ax.set_title("Top 50 probes (row z-score)\nN = Normal, T = Tumor")
fig.colorbar(im, ax=ax, label="z-score")
plt.tight_layout()
plt.savefig(FIG_DIR / "heatmap_top50.png", dpi=300)
plt.show()
plt.close()


# ==================================
# 5. BOXPLOTS OF TOP 4 PROBES
# ==================================

fig, axes = plt.subplots(2, 2, figsize=(8, 7))
for ax, probe in zip(axes.ravel(), res.head(4)["probe"]):
    n_vals = expr.loc[probe, samples[samples["group"] == "Normal"]["sample"]]
    t_vals = expr.loc[probe, samples[samples["group"] == "Tumor"]["sample"]]
    ax.boxplot([n_vals, t_vals], showfliers=False)
    ax.scatter(
        np.random.normal(1, 0.04, len(n_vals)), n_vals,
        c="tab:blue", s=20, zorder=3
    )
    ax.scatter(
        np.random.normal(2, 0.04, len(t_vals)), t_vals,
        c="tab:red", s=20, zorder=3
    )
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Normal", "Tumor"])
    ax.set_title(probe)
    ax.set_ylabel("log2 expression")
plt.tight_layout()
plt.savefig(FIG_DIR / "top_probes_boxplots.png", dpi=300)
plt.show()
plt.close()

print("\nSaved tables to:", TABLE_DIR)
print("Saved figures to:", FIG_DIR)