"""
Marketing Campaign – Full Data Analysis
Outputs:
  - analysis_results.json   (all stats, counts, etc.)
  - charts/                 (PNG charts)
"""

import os, json, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
CSV    = os.path.join(BASE, "marketing_campaign.csv")
CHARTS = os.path.join(BASE, "charts")
os.makedirs(CHARTS, exist_ok=True)

PALETTE = ["#3b82d4","#7c5cd8","#f59e0b","#10b981","#ef4444","#64748b","#f97316"]

# ── 1. READ ────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV, sep="\t")
raw_shape = df.shape

# ── 2. CLEAN ──────────────────────────────────────────────────────────────────
# (a) Missing values
missing_before = df.isnull().sum()
df["Income"].fillna(df["Income"].median(), inplace=True)
missing_after  = df.isnull().sum()

# (b) Age & derived columns
current_year = 2024
df["Age"] = current_year - df["Year_Birth"]
df = df[(df["Age"] >= 18) & (df["Age"] <= 100)]          # drop 3 outliers (age >100)

# (c) Total spending
spend_cols = ["MntWines","MntFruits","MntMeatProducts",
              "MntFishProducts","MntSweetProducts","MntGoldProds"]
df["TotalSpend"] = df[spend_cols].sum(axis=1)

# (d) Total purchases
purchase_cols = ["NumDealsPurchases","NumWebPurchases",
                 "NumCatalogPurchases","NumStorePurchases"]
df["TotalPurchases"] = df[purchase_cols].sum(axis=1)

# (e) Customer tenure (days since joining, relative to max date in data)
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
ref_date = df["Dt_Customer"].max()
df["Tenure_Days"] = (ref_date - df["Dt_Customer"]).dt.days

# (f) Campaign acceptance (any)
cmp_cols = ["AcceptedCmp1","AcceptedCmp2","AcceptedCmp3","AcceptedCmp4","AcceptedCmp5","Response"]
df["AnyAccepted"] = df[cmp_cols].any(axis=1).astype(int)

clean_shape = df.shape

# ── 3. STATISTICS ─────────────────────────────────────────────────────────────
desc = df[["Age","Income","TotalSpend","TotalPurchases","Recency","Tenure_Days"]].describe()

stats = {
    "raw_rows":    int(raw_shape[0]),
    "raw_cols":    int(raw_shape[1]),
    "clean_rows":  int(clean_shape[0]),
    "clean_cols":  int(clean_shape[1]),
    "missing_income_filled": int(missing_before["Income"]),
    "describe": desc.round(2).to_dict(),

    # Key metrics
    "avg_income":       round(df["Income"].mean(), 2),
    "median_income":    round(df["Income"].median(), 2),
    "avg_spend":        round(df["TotalSpend"].mean(), 2),
    "median_spend":     round(df["TotalSpend"].median(), 2),
    "avg_age":          round(df["Age"].mean(), 2),
    "campaign_accept_rate": round(df["AnyAccepted"].mean() * 100, 2),

    # Spend by category (mean)
    "spend_by_category": {c: round(df[c].mean(), 2) for c in spend_cols},

    # Education distribution
    "education_dist":    df["Education"].value_counts().to_dict(),

    # Marital status distribution
    "marital_dist":      df["Marital_Status"].value_counts().to_dict(),

    # Campaign acceptance per campaign
    "campaign_rates": {
        c: round(df[c].mean() * 100, 2)
        for c in ["AcceptedCmp1","AcceptedCmp2","AcceptedCmp3","AcceptedCmp4","AcceptedCmp5","Response"]
    },

    # Purchase channel share (sum)
    "channel_share": {
        "Deals":   int(df["NumDealsPurchases"].sum()),
        "Web":     int(df["NumWebPurchases"].sum()),
        "Catalog": int(df["NumCatalogPurchases"].sum()),
        "Store":   int(df["NumStorePurchases"].sum()),
    },

    # Income quartile spend
    "income_quartile_spend": (
        df.assign(IncomeQ=pd.qcut(df["Income"], 4,
                  labels=["Q1 Low","Q2","Q3","Q4 High"]))
          .groupby("IncomeQ")["TotalSpend"].mean().round(2).to_dict()
    ),
}

# ── 4. CHARTS ─────────────────────────────────────────────────────────────────

def savefig(name):
    path = os.path.join(CHARTS, name)
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close()
    return path

# 4.1 Age distribution
fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df["Age"], bins=25, color=PALETTE[0], edgecolor="white", linewidth=0.5)
ax.set_title("Age Distribution of Customers", fontsize=14, fontweight="bold")
ax.set_xlabel("Age"); ax.set_ylabel("Count")
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
plt.tight_layout()
savefig("age_distribution.png")

# 4.2 Income distribution
fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df["Income"].clip(upper=200000), bins=30,
        color=PALETTE[1], edgecolor="white", linewidth=0.5)
ax.set_title("Income Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Annual Income ($)"); ax.set_ylabel("Count")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:,.0f}"))
plt.tight_layout()
savefig("income_distribution.png")

# 4.3 Spend by product category (bar)
fig, ax = plt.subplots(figsize=(8,4))
cats   = [c.replace("Mnt","").replace("Products","").replace("Prods","") for c in spend_cols]
values = [stats["spend_by_category"][c] for c in spend_cols]
bars   = ax.bar(cats, values, color=PALETTE[:len(cats)], edgecolor="white")
ax.bar_label(bars, fmt="$%.0f", padding=4, fontsize=9)
ax.set_title("Average Spend per Product Category", fontsize=14, fontweight="bold")
ax.set_ylabel("Avg Spend ($)"); ax.set_ylim(0, max(values)*1.18)
plt.tight_layout()
savefig("spend_by_category.png")

# 4.4 Education distribution (horizontal bar)
edu = df["Education"].value_counts()
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.barh(edu.index, edu.values, color=PALETTE[:len(edu)], edgecolor="white")
ax.bar_label(bars, padding=4, fontsize=9)
ax.set_title("Education Level Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Customers")
ax.invert_yaxis()
plt.tight_layout()
savefig("education_distribution.png")

# 4.5 Marital status (pie)
mar = df["Marital_Status"].value_counts()
fig, ax = plt.subplots(figsize=(6,5))
wedges, texts, autotexts = ax.pie(
    mar.values, labels=mar.index, autopct="%1.1f%%",
    colors=PALETTE[:len(mar)], startangle=140,
    wedgeprops=dict(edgecolor="white", linewidth=1.2)
)
for t in autotexts: t.set_fontsize(9)
ax.set_title("Marital Status", fontsize=14, fontweight="bold")
plt.tight_layout()
savefig("marital_status.png")

# 4.6 Purchase channel comparison (bar)
ch = stats["channel_share"]
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(list(ch.keys()), list(ch.values()), color=PALETTE[:4], edgecolor="white")
ax.bar_label(bars, padding=4, fontsize=9)
ax.set_title("Total Purchases by Channel", fontsize=14, fontweight="bold")
ax.set_ylabel("Total Purchases")
plt.tight_layout()
savefig("purchase_channels.png")

# 4.7 Campaign acceptance rates (bar)
cmp_labels = ["Cmp 1","Cmp 2","Cmp 3","Cmp 4","Cmp 5","Final\nResponse"]
cmp_rates  = list(stats["campaign_rates"].values())
fig, ax = plt.subplots(figsize=(8,4))
bars = ax.bar(cmp_labels, cmp_rates, color=PALETTE[:6], edgecolor="white")
ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
ax.set_title("Campaign Acceptance Rates (%)", fontsize=14, fontweight="bold")
ax.set_ylabel("Acceptance Rate (%)"); ax.set_ylim(0, max(cmp_rates)*1.25)
plt.tight_layout()
savefig("campaign_acceptance.png")

# 4.8 Total spend vs Income (scatter)
fig, ax = plt.subplots(figsize=(8,5))
sc = ax.scatter(df["Income"], df["TotalSpend"],
                alpha=0.35, s=18, c=PALETTE[0], edgecolors="none")
ax.set_title("Total Spend vs Annual Income", fontsize=14, fontweight="bold")
ax.set_xlabel("Annual Income ($)"); ax.set_ylabel("Total Spend ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:,.0f}"))
# trend line
m, b = np.polyfit(df["Income"], df["TotalSpend"], 1)
x_line = np.linspace(df["Income"].min(), df["Income"].max(), 200)
ax.plot(x_line, m*x_line + b, color=PALETTE[1], linewidth=1.8, label="Trend")
ax.legend(fontsize=9)
plt.tight_layout()
savefig("spend_vs_income.png")

# 4.9 Average spend by income quartile
iq = stats["income_quartile_spend"]
fig, ax = plt.subplots(figsize=(7,4))
bars = ax.bar(list(iq.keys()), list(iq.values()), color=PALETTE[:4], edgecolor="white")
ax.bar_label(bars, fmt="$%.0f", padding=4, fontsize=9)
ax.set_title("Avg Total Spend by Income Quartile", fontsize=14, fontweight="bold")
ax.set_ylabel("Avg Total Spend ($)")
plt.tight_layout()
savefig("spend_by_income_quartile.png")

# 4.10 Recency distribution
fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df["Recency"], bins=20, color=PALETTE[4], edgecolor="white", linewidth=0.5)
ax.set_title("Customer Recency (Days Since Last Purchase)", fontsize=14, fontweight="bold")
ax.set_xlabel("Recency (days)"); ax.set_ylabel("Count")
plt.tight_layout()
savefig("recency_distribution.png")

# ── 5. SAVE JSON ──────────────────────────────────────────────────────────────
# Convert any numpy types to native Python
def convert(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, dict): return {k: convert(v) for k, v in obj.items()}
    if isinstance(obj, list): return [convert(i) for i in obj]
    return obj

with open(os.path.join(BASE, "analysis_results.json"), "w") as f:
    json.dump(convert(stats), f, indent=2)

print("DONE: Analysis complete.")
print(f"   Rows: {stats['raw_rows']} -> {stats['clean_rows']} (after cleaning)")
print(f"   Charts saved to: {CHARTS}")
print(f"   Results JSON: {BASE}/analysis_results.json")
