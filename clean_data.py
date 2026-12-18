"""
Cleans marketing_campaign.csv and outputs:
  - marketing_campaign_clean.csv
  - cleaning_report.json  (before/after for every step)
"""
import os, json
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CSV  = os.path.join(BASE, "marketing_campaign.csv")

df = pd.read_csv(CSV, sep="\t")
report = []

# ── STEP 1: Missing Income ────────────────────────────────────────────
before_missing = int(df["Income"].isnull().sum())
median_val = df["Income"].median()
df["Income"].fillna(median_val, inplace=True)
after_missing = int(df["Income"].isnull().sum())
report.append({
    "step": 1,
    "issue": "Missing Values",
    "column": "Income",
    "description": "24 customers had no income recorded.",
    "action": f"Filled with column median (${median_val:,.2f})",
    "before": f"{before_missing} missing values",
    "after": f"{after_missing} missing values",
    "rows_affected": before_missing,
    "rows_removed": 0,
    "severity": "medium"
})

# ── STEP 2: Age Outliers ──────────────────────────────────────────────
current_year = 2024
df["Age"] = current_year - df["Year_Birth"]
before_rows = len(df)
age_outlier_records = df[df["Age"] > 100][["ID","Year_Birth","Age"]].to_dict(orient="records")
df = df[df["Age"] <= 100]
after_rows = len(df)
removed = before_rows - after_rows
report.append({
    "step": 2,
    "issue": "Age Outliers",
    "column": "Year_Birth / Age",
    "description": "3 customers had impossible birth years (1893, 1899, 1900) resulting in ages of 124–131.",
    "action": "Removed rows where Age > 100",
    "before": f"{before_rows} rows, ages up to {int(df['Age'].max())+removed} (after re-calc: 3 records with age 124–131)",
    "after": f"{after_rows} rows, max age {int(df['Age'].max())}",
    "rows_affected": removed,
    "rows_removed": removed,
    "severity": "high",
    "removed_records": age_outlier_records
})

# ── STEP 3: Income Extreme Outlier ────────────────────────────────────
before_rows2 = len(df)
extreme_income = df[df["Income"] > 600000][["ID","Income"]].to_dict(orient="records")
df = df[df["Income"] <= 600000]
after_rows2 = len(df)
removed2 = before_rows2 - after_rows2
report.append({
    "step": 3,
    "issue": "Extreme Income Outlier",
    "column": "Income",
    "description": "1 customer had income of $666,666 — clearly a data entry error (next highest is ~$162K).",
    "action": "Removed row with Income > $600,000",
    "before": f"Max income: $666,666 ({before_rows2} rows)",
    "after": f"Max income: ${int(df['Income'].max()):,} ({after_rows2} rows)",
    "rows_affected": removed2,
    "rows_removed": removed2,
    "severity": "high",
    "removed_records": extreme_income
})

# ── STEP 4: Marital Status Noise ─────────────────────────────────────
noise_map  = {"Alone": "Single", "Absurd": "Single", "YOLO": "Single"}
before_noise = {k: int((df["Marital_Status"] == k).sum()) for k in noise_map}
df["Marital_Status"] = df["Marital_Status"].replace(noise_map)
after_noise  = {k: int((df["Marital_Status"] == k).sum()) for k in noise_map}
report.append({
    "step": 4,
    "issue": "Invalid Category Labels",
    "column": "Marital_Status",
    "description": "7 customers had nonsensical marital status entries: 'Alone' (3), 'Absurd' (2), 'YOLO' (2).",
    "action": "Remapped Alone / Absurd / YOLO → Single",
    "before": "Values: Alone=3, Absurd=2, YOLO=2",
    "after": f"All 7 remapped to 'Single'. Unique values now: {sorted(df['Marital_Status'].unique().tolist())}",
    "rows_affected": 7,
    "rows_removed": 0,
    "severity": "medium"
})

# ── STEP 5: Drop constant columns ────────────────────────────────────
dropped_cols = ["Z_CostContact", "Z_Revenue"]
before_cols = df.shape[1]
df.drop(columns=dropped_cols, inplace=True)
after_cols = df.shape[1]
report.append({
    "step": 5,
    "issue": "Constant / Useless Columns",
    "column": "Z_CostContact, Z_Revenue",
    "description": "Both columns contain the same value for every single row (Z_CostContact=3, Z_Revenue=11). They carry zero analytical value.",
    "action": "Dropped both columns",
    "before": f"{before_cols} columns",
    "after": f"{after_cols} columns",
    "rows_affected": 0,
    "rows_removed": 0,
    "severity": "low"
})

# ── STEP 6: Engineer Age column (already added above) ─────────────────
report.append({
    "step": 6,
    "issue": "No Direct Age Column",
    "column": "Year_Birth → Age",
    "description": "The dataset stores birth year, not age. Age is a more intuitive feature for analysis.",
    "action": "Created Age = 2024 − Year_Birth",
    "before": "Only Year_Birth available",
    "after": "New column 'Age' added (range 28–84)",
    "rows_affected": int(df.shape[0]),
    "rows_removed": 0,
    "severity": "info"
})

# ── STEP 7: TotalSpend column ─────────────────────────────────────────
spend_cols = ["MntWines","MntFruits","MntMeatProducts",
              "MntFishProducts","MntSweetProducts","MntGoldProds"]
df["TotalSpend"] = df[spend_cols].sum(axis=1)
report.append({
    "step": 7,
    "issue": "No Aggregated Spend Column",
    "column": "6 Mnt* cols → TotalSpend",
    "description": "Spending is split across 6 product columns. A single TotalSpend column enables overall spend analysis.",
    "action": "Created TotalSpend = sum of all 6 Mnt* columns",
    "before": "6 separate spend columns, no total",
    "after": f"New column 'TotalSpend' added (range ${int(df['TotalSpend'].min())}–${int(df['TotalSpend'].max())})",
    "rows_affected": int(df.shape[0]),
    "rows_removed": 0,
    "severity": "info"
})

# ── Final shape ───────────────────────────────────────────────────────
final = {
    "original_rows": 2240,
    "original_cols": 29,
    "clean_rows": int(df.shape[0]),
    "clean_cols": int(df.shape[1]),
    "rows_removed": 2240 - int(df.shape[0]),
    "cols_removed": 29 - int(df.shape[1]),
    "steps": report
}

# Save cleaned CSV
clean_path = os.path.join(BASE, "marketing_campaign_clean.csv")
df.to_csv(clean_path, index=False)

# Save report
out = os.path.join(BASE, "cleaning_report.json")
with open(out, "w") as f:
    json.dump(final, f, indent=2, default=str)

print("DONE.")
print(f"  Original : {final['original_rows']} rows x {final['original_cols']} cols")
print(f"  Cleaned  : {final['clean_rows']} rows x {final['clean_cols']} cols")
print(f"  Removed  : {final['rows_removed']} rows, {final['cols_removed']} cols dropped")
for s in report:
    tag = "[REMOVED]" if s["rows_removed"] > 0 else "[FIXED ]" if s["rows_affected"] > 0 else "[INFO  ]"
    print(f"  Step {s['step']} {tag} {s['issue']} — {s['rows_affected']} rows affected")
