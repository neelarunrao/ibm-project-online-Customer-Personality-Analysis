"""
Generates correlation charts:
  - Full heatmap of numeric columns
  - Top correlated pairs scatter plots
  - Bar chart of top 15 absolute correlations with TotalSpend
  - Bar chart of top 15 absolute correlations with Income
Outputs: charts/corr/ and correlation_stats.json
"""
import os, json, itertools
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap

BASE   = os.path.dirname(os.path.abspath(__file__))
CSV    = os.path.join(BASE, "marketing_campaign.csv")
OUTDIR = os.path.join(BASE, "charts", "corr")
os.makedirs(OUTDIR, exist_ok=True)

# ── Load & clean ──────────────────────────────────────────────────────
df = pd.read_csv(CSV, sep="\t")
df["Income"] = df["Income"].fillna(df["Income"].median())
df["Age"] = 2024 - df["Year_Birth"]
df = df[df["Age"] <= 100]
df = df[df["Income"] <= 600000]
df["Marital_Status"] = df["Marital_Status"].replace(
    {"Alone": "Single", "Absurd": "Single", "YOLO": "Single"})
df.drop(columns=["Z_CostContact", "Z_Revenue"], inplace=True)
spend_cols = ["MntWines","MntFruits","MntMeatProducts",
              "MntFishProducts","MntSweetProducts","MntGoldProds"]
df["TotalSpend"] = df[spend_cols].sum(axis=1)

# ── Select numeric columns ────────────────────────────────────────────
NUM_COLS = [
    "Age","Income","TotalSpend",
    "MntWines","MntFruits","MntMeatProducts","MntFishProducts",
    "MntSweetProducts","MntGoldProds",
    "NumWebPurchases","NumStorePurchases","NumCatalogPurchases",
    "NumDealsPurchases","NumWebVisitsMonth","Recency",
    "AcceptedCmp1","AcceptedCmp2","AcceptedCmp3","AcceptedCmp4","AcceptedCmp5",
    "Complain","Response","Kidhome","Teenhome"
]
num_df = df[NUM_COLS]
corr   = num_df.corr(method="pearson")

# ── Custom diverging colourmap ─────────────────────────────────────────
cmap = LinearSegmentedColormap.from_list(
    "custom_div",
    ["#2563eb","#93c5fd","#f9fafb","#fca5a5","#dc2626"],
    N=256
)

# ── 1. Full correlation heatmap ───────────────────────────────────────
n = len(NUM_COLS)
fig, ax = plt.subplots(figsize=(16, 13))
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Pearson r")

ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels(NUM_COLS, rotation=45, ha="right", fontsize=8.5)
ax.set_yticklabels(NUM_COLS, fontsize=8.5)
ax.set_title("Full Correlation Heatmap — All Numeric Columns",
             fontsize=14, fontweight="bold", pad=14)

for i in range(n):
    for j in range(n):
        val = corr.values[i, j]
        txt_color = "white" if abs(val) > 0.65 else "#1f2328"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=6.5, color=txt_color)

plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "corr_heatmap_full.png"),
            dpi=130, bbox_inches="tight", facecolor="white")
plt.close()
print("  Generated: corr_heatmap_full.png")

# ── 2. Key features heatmap (fewer columns, more readable) ────────────
KEY_COLS = ["Age","Income","TotalSpend","MntWines","MntMeatProducts",
            "NumWebPurchases","NumStorePurchases","NumCatalogPurchases",
            "NumWebVisitsMonth","Recency","Kidhome","Teenhome","Response"]
corr_key = num_df[KEY_COLS].corr()
nk = len(KEY_COLS)

fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr_key.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Pearson r")
ax.set_xticks(range(nk)); ax.set_yticks(range(nk))
ax.set_xticklabels(KEY_COLS, rotation=40, ha="right", fontsize=9.5)
ax.set_yticklabels(KEY_COLS, fontsize=9.5)
ax.set_title("Correlation Heatmap — Key Features",
             fontsize=14, fontweight="bold", pad=14)
for i in range(nk):
    for j in range(nk):
        val = corr_key.values[i, j]
        txt_color = "white" if abs(val) > 0.60 else "#1f2328"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=9, color=txt_color, fontweight="600" if abs(val)>0.4 else "normal")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "corr_heatmap_key.png"),
            dpi=130, bbox_inches="tight", facecolor="white")
plt.close()
print("  Generated: corr_heatmap_key.png")

# ── 3. Top correlations with TotalSpend ──────────────────────────────
ts_corr = corr["TotalSpend"].drop("TotalSpend").abs().sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#3b82d4" if corr["TotalSpend"][c] > 0 else "#ef4444" for c in ts_corr.index]
bars = ax.barh(ts_corr.index[::-1], ts_corr.values[::-1], color=colors[::-1], edgecolor="white")
ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
ax.set_title("Correlation with Total Spend (absolute)", fontsize=13, fontweight="bold")
ax.set_xlabel("|Pearson r|"); ax.set_xlim(0, 1.05)
ax.axvline(0.5, color="#adb5bd", linestyle="--", linewidth=1)
ax.text(0.51, 0.02, "r=0.5", fontsize=8, color="#adb5bd",
        transform=ax.get_xaxis_transform())
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "corr_totalspend_bar.png"),
            dpi=130, bbox_inches="tight", facecolor="white")
plt.close()
print("  Generated: corr_totalspend_bar.png")

# ── 4. Top correlations with Income ──────────────────────────────────
inc_corr = corr["Income"].drop("Income").abs().sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(9, 5))
colors2 = ["#7c5cd8" if corr["Income"][c] > 0 else "#ef4444" for c in inc_corr.index]
bars2 = ax.barh(inc_corr.index[::-1], inc_corr.values[::-1], color=colors2[::-1], edgecolor="white")
ax.bar_label(bars2, fmt="%.2f", padding=4, fontsize=9)
ax.set_title("Correlation with Income (absolute)", fontsize=13, fontweight="bold")
ax.set_xlabel("|Pearson r|"); ax.set_xlim(0, 1.05)
ax.axvline(0.5, color="#adb5bd", linestyle="--", linewidth=1)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "corr_income_bar.png"),
            dpi=130, bbox_inches="tight", facecolor="white")
plt.close()
print("  Generated: corr_income_bar.png")

# ── 5. Top 6 scatter plots (strongest pairs excluding self) ──────────
# Find top unique pairs
pairs = []
cols  = NUM_COLS.copy()
for i, c1 in enumerate(cols):
    for c2 in cols[i+1:]:
        r = corr.loc[c1, c2]
        pairs.append((abs(r), r, c1, c2))
pairs.sort(reverse=True)
top_pairs = [(r, c1, c2) for _, r, c1, c2 in pairs[:6]]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
palette = ["#3b82d4","#7c5cd8","#10b981","#f59e0b","#ef4444","#64748b"]

for idx, (r, c1, c2) in enumerate(top_pairs):
    ax = axes[idx]
    ax.scatter(df[c1], df[c2], alpha=0.25, s=12,
               color=palette[idx], edgecolors="none")
    m, b = np.polyfit(df[c1].fillna(0), df[c2].fillna(0), 1)
    x_line = np.linspace(df[c1].min(), df[c1].max(), 200)
    ax.plot(x_line, m*x_line + b, color="#1f2328", linewidth=1.5)
    ax.set_xlabel(c1, fontsize=9)
    ax.set_ylabel(c2, fontsize=9)
    direction = "positive" if r > 0 else "negative"
    ax.set_title(f"r = {r:.3f}  ({direction})", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=8)

plt.suptitle("Top 6 Strongest Correlated Pairs", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "corr_top_scatter.png"),
            dpi=130, bbox_inches="tight", facecolor="white")
plt.close()
print("  Generated: corr_top_scatter.png")

# ── 6. Income vs TotalSpend highlighted scatter ───────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
sc = ax.scatter(df["Income"], df["TotalSpend"],
                c=df["Age"], cmap="Blues", alpha=0.4, s=15, vmin=25, vmax=85)
plt.colorbar(sc, ax=ax, label="Age", fraction=0.03)
m, b = np.polyfit(df["Income"], df["TotalSpend"], 1)
x_l = np.linspace(df["Income"].min(), df["Income"].max(), 300)
ax.plot(x_l, m*x_l + b, color="#ef4444", linewidth=2, label=f"Trend (r={corr.loc['Income','TotalSpend']:.2f})")
ax.set_xlabel("Annual Income ($)"); ax.set_ylabel("Total Spend ($)")
ax.set_title("Income vs Total Spend  (coloured by Age)", fontsize=13, fontweight="bold")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:,.0f}"))
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "corr_income_vs_spend.png"),
            dpi=130, bbox_inches="tight", facecolor="white")
plt.close()
print("  Generated: corr_income_vs_spend.png")

# ── Save correlation data ─────────────────────────────────────────────
# Top pairs list (all pairs with |r| > 0.3)
strong_pairs = [
    {"col1": c1, "col2": c2, "r": round(float(r), 3),
     "direction": "positive" if r > 0 else "negative",
     "strength": "Strong" if abs(r) >= 0.6 else "Moderate" if abs(r) >= 0.3 else "Weak"}
    for _, r, c1, c2 in pairs if abs(r) >= 0.25
]

corr_json = {
    "top_pairs": strong_pairs[:30],
    "totalspend_top": {c: round(float(corr["TotalSpend"][c]), 3)
                       for c in ts_corr.index},
    "income_top": {c: round(float(corr["Income"][c]), 3)
                   for c in inc_corr.index},
}
with open(os.path.join(BASE, "correlation_stats.json"), "w") as f:
    json.dump(corr_json, f, indent=2)

print("DONE: All correlation charts generated.")
