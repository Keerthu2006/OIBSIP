# Level 1 · Task 3 — Cleaning Data

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, numpy, matplotlib, seaborn

## Objective
Transform a deliberately messy customer dataset into a clean, analysis-ready table with documented decisions for missing values, duplicates, standardization, outliers, and data types.

## Dataset
- messy_customer_data.csv (1,245 raw rows) → cleaned_customer_data.csv (1,200 clean rows)
- *Every transformation is captured in `outputs/before_after_summary.csv` and exported to `cleaned_customer_data.csv`.*

## Key Highlights & Results
- **Duplicates removed:** 45 exact duplicate rows dropped (`1,245 → 1,200`).
- **Missing values resolved:** `272 → 0` (numeric columns imputed with median to resist skew; categorical columns with mode).
- **Standardization:** Gender collapsed from 8 variants → 2 (`Male`, `Female`); Cities from 10 variants → 4 (`Bengaluru`, `Chennai`, `Mumbai`, `New Delhi`); Dates parsed to `datetime64[ns]`.
- **Anomalies & Outliers:** 13 impossible ages (`<18` or `>100`) corrected and imputed; extreme `Total_Spend` and `Annual_Income` outliers Winsorized (capped) via the **1.5 × IQR** rule.
- **Data Types fixed:** `Customer_ID` (`float64 → object`), `Annual_Income` (`object` with `$`/`,` → `float64`), `Signup_Date` (`object → datetime64[ns]`).

## Repository Contents
- `Data_Cleaning_Pipeline.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_missing_values_before_after.png`
- `outputs/02_outliers_before_after.png`
- `outputs/03_gender_standardization.png`

## How to Run
```bash
python run_analysis.py
```
Or open `Data_Cleaning_Pipeline.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
