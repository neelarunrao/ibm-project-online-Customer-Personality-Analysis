Customer Personality: Designing Marketing Segments (P32)

An end-to-end data profiling, cleaning, feature engineering, statistical analysis, segmentation, and visual reporting project built on the **Kaggle Customer Personality Analysis** dataset (`marketing_campaign.csv`), analysed with Python (`scipy`, `scikit-learn`, `matplotlib`) and presented via an interactive HTML summary dashboard (`p32_full_analysis_3.html`).

Project Overview

Author: Neel A Rao (Roll No. `26250161`, MCA 1st Year, St. Aloysius University)
Dataset: `marketing_campaign.csv` (Kaggle: [Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis))
Granularity: Customer-level (1 row = 1 unique customer, `ID` primary key, 0 duplicate IDs/rows)
Time Coverage: 2 years of customer activity/enrolments (Jul 2012 – Jun 2014)
Shape: `2,240 × 29` raw → `2,236 × 27` cleaned (after removing 2 zero-variance columns, 3 impossible birth years, and 1 extreme income outlier)

What's Inside

Table & Profile (S1): 29-column data dictionary, missingness summary (`Income` 1.07% missing), and granularity notes.
Data Cleaning (S2):7-step before/after log (`Dt_Customer` parsing, median income imputation for 24 nulls, outlier/age fixes, marital label remapping, duplicate check, constant-column removal).
Feature Engineering (S3): 15 derived features (`Age`, `TotalSpend`, `Children`, `TotalPurchases`, channel share ratios, enrolment date parts, `pd.cut`/`pd.qcut` bins, `AnyAccepted`) plus `groupby` and pivot summaries.
Distribution Analysis (S4): Skewness/kurtosis checks, `log1p` transforms on heavily skewed spend columns, IQR/z-score outlier counts, Q-Q plots, and responder overlays.
Statistics & Segmentation (S5): 95% confidence intervals (mean & bootstrap median), `n=30` vs `n=300` CI comparison, Welch t-test (`d = 0.699`), 1,000-run permutation test, Chi-square (`V = 0.152`), and 3 K-Means segments (*Premium Shoppers*, *Mid-Market Buyers*, *Budget Conscious*).
Correlation (S6): Spearman rank correlations, numeric-vs-categorical views, crosstabs, pairplots, and outlier-highlighted scatter plots.
Visualisations & Insights (S7–S8): 5 ranked insights, limitations, next steps, and actionable recommendations.

Key Findings

Income drives spend: Spearman `ρ = 0.849` with `TotalSpend` (`p < 0.001`); *Premium Shoppers* average `$1,297.50` vs `$149.10` for *Budget Conscious*.
Responders already spend more: `$987.39` mean spend for responders vs `$539.01` for non-responders (Welch `t = 10.85`, `p < 0.0001`, Cohen's `d = 0.699`).
Core categories: `MntMeatProducts` (`ρ = 0.939`) and `MntWines` (`ρ = 0.927`) dominate total spend.
Household size headwind: More children correlate negatively with spend (`ρ ≈ -0.56`).
Education lift: `PhD` holders show the highest response rate (`20.82%`) vs `Basic` (`3.70%`).


* Data reflects 2012–2014 behaviour and lacks geographic columns (cities/countries).
* Correlations are associative rather than causal; validate campaign targeting with a predictive model (e.g., logistic regression/XGBoost) and an A/B test.
