"""
Full data diagnostic — finds every issue in marketing_campaign.csv
Outputs: diagnostic_results.json
"""
import os, json
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CSV  = os.path.join(BASE, "marketing_campaign.csv")

df = pd.read_csv(CSV, sep="\t")

results = {}

# ── 1. Shape ──────────────────────────────────────────────────────────
results["shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}

# ── 2. Missing values ─────────────────────────────────────────────────
missing = df.isnull().sum()
results["missing"] = {
    col: int(cnt) for col, cnt in missing.items() if cnt > 0
}

# ── 3. Duplicate rows ─────────────────────────────────────────────────
dup_full  = int(df.duplicated().sum())
dup_id    = int(df.duplicated(subset=["ID"]).sum())
results["duplicates"] = {
    "full_row_duplicates": dup_full,
    "duplicate_IDs": dup_id,
    "duplicate_ID_values": df[df.duplicated(subset=["ID"], keep=False)]["ID"].tolist()
}

# ── 4. Age / Year_Birth outliers ──────────────────────────────────────
current_year = 2024
df["Age"] = current_year - df["Year_Birth"]
age_issues = df[df["Age"] > 100][["ID","Year_Birth","Age"]]
results["age_outliers"] = {
    "count": len(age_issues),
    "records": age_issues.to_dict(orient="records")
}

# ── 5. Income outliers (IQR method) ──────────────────────────────────
Q1 = df["Income"].quantile(0.25)
Q3 = df["Income"].quantile(0.75)
IQR = Q3 - Q1
income_upper = Q3 + 3 * IQR      # very generous — only extreme outliers
income_outliers = df[df["Income"] > income_upper][["ID","Income"]]
results["income_outliers"] = {
    "Q1": round(float(Q1),2), "Q3": round(float(Q3),2), "IQR": round(float(IQR),2),
    "upper_fence_3x": round(float(income_upper),2),
    "count": len(income_outliers),
    "records": income_outliers.head(10).to_dict(orient="records")
}

# ── 6. Marital status noise ───────────────────────────────────────────
mar_counts = df["Marital_Status"].value_counts().to_dict()
noise_vals = {k:v for k,v in mar_counts.items()
              if k in ["Alone","Absurd","YOLO"]}
results["marital_noise"] = {
    "all_values": mar_counts,
    "noise_values": noise_vals,
    "noise_count": sum(noise_vals.values())
}

# ── 7. Education check ────────────────────────────────────────────────
results["education_values"] = df["Education"].value_counts().to_dict()

# ── 8. Negative or impossible numeric values ──────────────────────────
spend_cols    = ["MntWines","MntFruits","MntMeatProducts",
                 "MntFishProducts","MntSweetProducts","MntGoldProds"]
purchase_cols = ["NumDealsPurchases","NumWebPurchases",
                 "NumCatalogPurchases","NumStorePurchases","NumWebVisitsMonth"]
neg_issues = {}
for col in spend_cols + purchase_cols:
    n = int((df[col] < 0).sum())
    if n > 0:
        neg_issues[col] = n
results["negative_values"] = neg_issues if neg_issues else "none found"

# ── 9. Z_CostContact and Z_Revenue (should be constants) ─────────────
results["constant_cols"] = {
    "Z_CostContact": df["Z_CostContact"].unique().tolist(),
    "Z_Revenue":     df["Z_Revenue"].unique().tolist()
}

# ── 10. Binary columns — values outside 0/1 ──────────────────────────
binary_cols = ["AcceptedCmp1","AcceptedCmp2","AcceptedCmp3",
               "AcceptedCmp4","AcceptedCmp5","Complain","Response"]
bad_binary = {}
for col in binary_cols:
    bad = df[~df[col].isin([0,1])][col].unique().tolist()
    if bad:
        bad_binary[col] = bad
results["bad_binary_values"] = bad_binary if bad_binary else "none found"

# ── 11. Date format check ─────────────────────────────────────────────
try:
    parsed = pd.to_datetime(df["Dt_Customer"], dayfirst=True, errors="coerce")
    bad_dates = int(parsed.isnull().sum())
    results["date_check"] = {
        "bad_dates": bad_dates,
        "sample_values": df["Dt_Customer"].head(5).tolist(),
        "min_date": str(parsed.min().date()),
        "max_date": str(parsed.max().date())
    }
except Exception as e:
    results["date_check"] = {"error": str(e)}

# ── 12. Recency range ─────────────────────────────────────────────────
results["recency_range"] = {
    "min": int(df["Recency"].min()),
    "max": int(df["Recency"].max())
}

# ── Summary ──────────────────────────────────────────────────────────
results["summary"] = {
    "issues_found": [
        f"Missing Income: {results['missing'].get('Income', 0)} rows",
        f"Age outliers (born before 1924): {results['age_outliers']['count']} rows",
        f"Income extreme outliers (>3xIQR): {results['income_outliers']['count']} rows",
        f"Marital Status noise values (Alone/Absurd/YOLO): {results['marital_noise']['noise_count']} rows",
        f"Duplicate full rows: {results['duplicates']['full_row_duplicates']}",
        f"Duplicate IDs: {results['duplicates']['duplicate_IDs']}",
    ]
}

out = os.path.join(BASE, "diagnostic_results.json")
with open(out, "w") as f:
    json.dump(results, f, indent=2, default=str)

print("DONE: diagnostic_results.json written.")
for issue in results["summary"]["issues_found"]:
    print(" ->", issue)
