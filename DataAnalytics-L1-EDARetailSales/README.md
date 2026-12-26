# Level 1 · Task 1 — EDA on Retail Sales Data

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, numpy, matplotlib, seaborn

## Objective
Perform a thorough Exploratory Data Analysis (EDA) on retail sales transactions to uncover seasonal patterns, customer demographics, top-selling products, and actionable business insights.

## Dataset
- retail_sales_dataset.csv (2,500 transactions, 2023–2024)
- *Dataset is a realistic synthetic benchmark matching standard retail sales schema (Kaggle-compatible).*

## Key Highlights & Results
- Total Revenue: **$388,578.55** across **5,236 units sold** (Average Order Value: **$155.43**).
- Peak Sales Month: **December 2024 ($26,565.47)** driven by strong Q4 holiday demand.
- Top Revenue Category: **Electronics ($150,267.30)**; Top Product by Units: **Running Shoes (436 units)**.
- Actionable Recommendations: (1) Front-load Q4 Electronics inventory by October, (2) Bundle high-volume Running Shoes with Sports accessories to lift AOV, (3) Run targeted digital-wallet/UPI loyalty perks for the core 26–45 age demographic, (4) Review 15–20% discount tiers where customer rating dips slightly.

## Repository Contents
- `EDA_Retail_Sales.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_time_series_sales.png`
- `outputs/02_customer_demographics.png`
- `outputs/03_product_analysis.png`
- `outputs/04_correlation_heatmap.png`
- `outputs/05_aov_insights.png`

## How to Run
```bash
python run_analysis.py
```
Or open `EDA_Retail_Sales.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
