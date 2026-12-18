"""
Generates distribution charts (histogram + boxplot side-by-side) for all numeric columns.
Also generates categorical bar charts and outputs distribution_stats.json
Saves to: charts/dist/
"""
import os, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats as scipy_stats

BASE   = os.path.dirname(os.path.abspath(__file__))
CSV    = os.path.join(BASE, "marketing_campaign.csv")
OUTDIR = os.path.join(BASE, "charts", "dist")
os.makedirs(OUTDIR, exist_ok=True)

# ── Load & clean (mirror clean_data.py steps) ─────────────────────────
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

# ── Colour palette ────────────────────────────────────────────────────
HIST_COLOR = "#3b82d4"
BOX_COLOR  = "#7c5cd8"
CAT_COLOR  = "#10b981"

# ── Helper: detect distribution shape ─────────────────────────────────
def detect_distribution(series):
    s = series.dropna()
    skew  = round(float(s.skew()), 2)
    kurt  = round(float(s.kurtosis()), 2)
    # Shapiro-Wilk on a sample
    sample = s.sample(min(500, len(s)), random_state=42)
    _, p_val = scipy_stats.shapiro(sample)
    p_val = round(float(p_val), 4)
    if   abs(skew) < 0.5 and p_val > 0.05:  shape = "Normal"
    elif abs(skew) < 0.5:                    shape = "Near-Normal"
    elif skew > 1.5:                         shape = "Highly Right-Skewed"
    elif skew > 0.5:                         shape = "Right-Skewed"
    elif skew < -1.5:                        shape = "Highly Left-Skewed"
    elif skew < -0.5:                        shape = "Left-Skewed"
    else:                                     shape = "Roughly Symmetric"
    outliers = int(((s - s.mean()).abs() > 3 * s.std()).sum())
    return {"skewness": skew, "kurtosis": kurt, "shapiro_p": p_val,
            "shape": shape, "outliers_3std": outliers}

# ── Numeric columns to analyse ────────────────────────────────────────
NUM_COLS = [
    ("Age",                 "Age of Customers"),
    ("Income",              "Annual Income ($)"),
    ("TotalSpend",          "Total Spend ($)"),
    ("MntWines",            "Wine Spend ($)"),
    ("MntFruits",           "Fruit Spend ($)"),
    ("MntMeatProducts",     "Meat Spend ($)"),
    ("MntFishProducts",     "Fish Spend ($)"),
    ("MntSweetProducts",    "Sweet Spend ($)"),
    ("MntGoldProds",        "Gold Spend ($)"),
    ("NumWebPurchases",     "Web Purchases"),
    ("NumStorePurchases",   "Store Purchases"),
    ("NumCatalogPurchases", "Catalog Purchases"),
    ("NumDealsPurchases",   "Deal Purchases"),
    ("NumWebVisitsMonth",   "Web Visits / Month"),
    ("Recency",             "Recency (days)"),
]

CAT_COLS = [
    ("Education",      "Education Level"),
    ("Marital_Status", "Marital Status"),
]

dist_stats = {}

# ── Per-column: histogram + boxplot side by side ───────────────────────
for col, label in NUM_COLS:
    s = df[col].dropna()
    info = detect_distribution(s)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4),
                                    gridspec_kw={"width_ratios": [2.2, 1]})
    fig.suptitle(f"{label}", fontsize=14, fontweight="bold", y=1.01)

    # Histogram
    n_bins = min(40, max(15, int(len(s)**0.5)))
    ax1.hist(s, bins=n_bins, color=HIST_COLOR, edgecolor="white", linewidth=0.4, alpha=0.9)
    ax1.axvline(s.mean(),   color="#ef4444", linewidth=1.5, linestyle="--", label=f"Mean {s.mean():.1f}")
    ax1.axvline(s.median(), color="#f59e0b", linewidth=1.5, linestyle="-",  label=f"Median {s.median():.1f}")
    ax1.legend(fontsize=9, framealpha=0.8)
    ax1.set_xlabel(label, fontsize=10)
    ax1.set_ylabel("Frequency", fontsize=10)
    ax1.set_title("Histogram", fontsize=11, color="#57606a")
    ax1.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Annotation box
    textstr = (f"Shape: {info['shape']}\n"
               f"Skew: {info['skewness']}  |  Kurt: {info['kurtosis']}\n"
               f"Outliers (3σ): {info['outliers_3std']}")
    ax1.text(0.98, 0.97, textstr, transform=ax1.transAxes,
             fontsize=8.5, va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7f8fa",
                       edgecolor="#e5e7eb", alpha=0.95))

    # Boxplot
    bp = ax2.boxplot(s, patch_artist=True, vert=True,
                     medianprops=dict(color="#f59e0b", linewidth=2),
                     whiskerprops=dict(color="#57606a"),
                     capprops=dict(color="#57606a"),
                     flierprops=dict(marker="o", markerfacecolor="#ef4444",
                                     markersize=3, alpha=0.5, linewidth=0))
    for patch in bp["boxes"]:
        patch.set_facecolor(BOX_COLOR)
        patch.set_alpha(0.7)
    ax2.set_ylabel(label, fontsize=10)
    ax2.set_title("Box Plot", fontsize=11, color="#57606a")
    ax2.set_xticks([])

    # Stats inside boxplot
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    ax2.text(1.08, s.median(), f"Med\n{s.median():.0f}",
             fontsize=7.5, va="center", color="#b45309",
             transform=ax2.get_yaxis_transform())

    plt.tight_layout()
    fname = f"dist_{col.lower()}.png"
    plt.savefig(os.path.join(OUTDIR, fname), dpi=130,
                bbox_inches="tight", facecolor="white")
    plt.close()

    dist_stats[col] = {
        "label": label, "type": "numerical",
        "count": int(s.count()),
        "mean": round(float(s.mean()), 2),
        "median": round(float(s.median()), 2),
        "std": round(float(s.std()), 2),
        "min": round(float(s.min()), 2),
        "max": round(float(s.max()), 2),
        "q1": round(float(s.quantile(0.25)), 2),
        "q3": round(float(s.quantile(0.75)), 2),
        "chart": fname,
        **info
    }
    print(f"  Generated: {fname}  [{info['shape']}]")

# ── Categorical bar charts ─────────────────────────────────────────────
for col, label in CAT_COLS:
    vc = df[col].value_counts()
    pct = (vc / vc.sum() * 100).round(1)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(vc.index, vc.values,
                  color=[CAT_COLOR, "#3b82d4", "#7c5cd8",
                         "#f59e0b", "#ef4444", "#64748b"][:len(vc)],
                  edgecolor="white", linewidth=0.5)
    for bar, pv in zip(bars, pct.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + vc.max()*0.01,
                f"{pv}%", ha="center", va="bottom", fontsize=9, fontweight="600")
    ax.set_title(f"{label} Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count"); ax.set_xlabel(col)
    ax.set_ylim(0, vc.max() * 1.15)
    plt.tight_layout()
    fname = f"dist_{col.lower()}.png"
    plt.savefig(os.path.join(OUTDIR, fname), dpi=130,
                bbox_inches="tight", facecolor="white")
    plt.close()
    dist_stats[col] = {
        "label": label, "type": "categorical",
        "unique_values": int(vc.count()),
        "value_counts": vc.to_dict(),
        "chart": fname
    }
    print(f"  Generated: {fname}")

# ── Save stats JSON ───────────────────────────────────────────────────
with open(os.path.join(BASE, "distribution_stats.json"), "w") as f:
    json.dump(dist_stats, f, indent=2)

print("DONE: All distribution charts generated.")
print(f"  Saved to: {OUTDIR}")
