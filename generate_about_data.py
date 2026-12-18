"""
Generates about_data.json — column metadata + first 20 rows for the About Data section.
"""
import os, json
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CSV  = os.path.join(BASE, "marketing_campaign.csv")

df = pd.read_csv(CSV, sep="\t")

# ── Column classification ──────────────────────────────────────────────
UNIQUE_COLS      = ["ID"]
CATEGORICAL_COLS = ["Education", "Marital_Status", "Dt_Customer",
                    "AcceptedCmp1","AcceptedCmp2","AcceptedCmp3",
                    "AcceptedCmp4","AcceptedCmp5","Complain","Response"]
# everything else → numerical

col_descriptions = {
    "ID":                    "Unique customer identifier",
    "Year_Birth":            "Customer's year of birth",
    "Education":             "Highest education level attained",
    "Marital_Status":        "Current marital status",
    "Income":                "Annual household income (USD)",
    "Kidhome":               "Number of small children in household",
    "Teenhome":              "Number of teenagers in household",
    "Dt_Customer":           "Date the customer enrolled with the company",
    "Recency":               "Days since the customer's last purchase",
    "MntWines":              "Amount spent on wine in the last 2 years ($)",
    "MntFruits":             "Amount spent on fruits in the last 2 years ($)",
    "MntMeatProducts":       "Amount spent on meat in the last 2 years ($)",
    "MntFishProducts":       "Amount spent on fish in the last 2 years ($)",
    "MntSweetProducts":      "Amount spent on sweets in the last 2 years ($)",
    "MntGoldProds":          "Amount spent on gold products in the last 2 years ($)",
    "NumDealsPurchases":     "Number of purchases made with a discount",
    "NumWebPurchases":       "Number of purchases made through the website",
    "NumCatalogPurchases":   "Number of purchases made via catalogue",
    "NumStorePurchases":     "Number of purchases made directly in stores",
    "NumWebVisitsMonth":     "Number of website visits in the last month",
    "AcceptedCmp1":          "1 if customer accepted offer in Campaign 1, else 0",
    "AcceptedCmp2":          "1 if customer accepted offer in Campaign 2, else 0",
    "AcceptedCmp3":          "1 if customer accepted offer in Campaign 3, else 0",
    "AcceptedCmp4":          "1 if customer accepted offer in Campaign 4, else 0",
    "AcceptedCmp5":          "1 if customer accepted offer in Campaign 5, else 0",
    "Complain":              "1 if customer complained in the last 2 years, else 0",
    "Z_CostContact":         "Fixed cost of contacting a customer (constant = 3)",
    "Z_Revenue":             "Fixed revenue from a responding customer (constant = 11)",
    "Response":              "1 if customer accepted the final campaign offer, else 0",
}

columns_meta = []
for col in df.columns:
    if col in UNIQUE_COLS:
        col_type = "unique"
    elif col in CATEGORICAL_COLS:
        col_type = "categorical"
    else:
        col_type = "numerical"
    columns_meta.append({
        "name":        col,
        "type":        col_type,
        "dtype":       str(df[col].dtype),
        "nulls":       int(df[col].isnull().sum()),
        "description": col_descriptions.get(col, "")
    })

# ── First 20 rows as list of dicts ────────────────────────────────────
rows = df.head(20).replace({np.nan: None}).to_dict(orient="records")

result = {
    "total_rows":    int(df.shape[0]),
    "total_cols":    int(df.shape[1]),
    "columns_meta":  columns_meta,
    "sample_rows":   rows,
}

out = os.path.join(BASE, "about_data.json")
with open(out, "w") as f:
    json.dump(result, f, indent=2, default=str)

print("DONE: about_data.json written.")
print(f"  Columns: {df.shape[1]}, Rows exported: 20")
