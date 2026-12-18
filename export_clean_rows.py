"""
Exports the full cleaned dataset rows to clean_rows.json (all 2236 rows)
for embedding in the HTML scrollable table.
"""
import os, json
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(BASE, "marketing_campaign.csv"), sep="\t")

# Apply same cleaning steps
df["Income"] = df["Income"].fillna(df["Income"].median())
df["Age"] = 2024 - df["Year_Birth"]
df = df[df["Age"] <= 100].copy()
df = df[df["Income"] <= 600000].copy()
df["Marital_Status"] = df["Marital_Status"].replace(
    {"Alone": "Single", "Absurd": "Single", "YOLO": "Single"})
df.drop(columns=["Z_CostContact", "Z_Revenue"], inplace=True)
spend_cols = ["MntWines","MntFruits","MntMeatProducts",
              "MntFishProducts","MntSweetProducts","MntGoldProds"]
df["TotalSpend"] = df[spend_cols].sum(axis=1)

# Round floats
df["Income"] = df["Income"].round(0).astype(int)
df["TotalSpend"] = df["TotalSpend"].astype(int)

# Column order — put Age and TotalSpend near the front
cols = ["ID","Age","Year_Birth","Education","Marital_Status","Income",
        "Kidhome","Teenhome","Dt_Customer","Recency","TotalSpend",
        "MntWines","MntFruits","MntMeatProducts","MntFishProducts",
        "MntSweetProducts","MntGoldProds",
        "NumDealsPurchases","NumWebPurchases","NumCatalogPurchases",
        "NumStorePurchases","NumWebVisitsMonth",
        "AcceptedCmp1","AcceptedCmp2","AcceptedCmp3","AcceptedCmp4","AcceptedCmp5",
        "Complain","Response"]
df = df[cols]

rows = df.replace({np.nan: None}).to_dict(orient="records")

out = {
    "total_rows": len(rows),
    "columns": cols,
    "rows": rows
}

with open(os.path.join(BASE, "clean_rows.json"), "w") as f:
    json.dump(out, f, separators=(",", ":"), default=str)

print(f"DONE: {len(rows)} rows exported to clean_rows.json")
print(f"  Columns: {len(cols)}")
