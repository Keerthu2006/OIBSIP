# Level 1 · Task 2 — Customer Segmentation Analysis

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, scikit-learn (StandardScaler, KMeans), matplotlib, seaborn

## Objective
Apply RFM (Recency, Frequency, Monetary) feature engineering and K-Means clustering to segment e-commerce customers into actionable marketing personas.

## Dataset
- ecommerce_customer_transactions.csv (4,333 raw rows → 4,278 cleaned rows, 599 unique customers)
- *Dataset mirrors UCI Online Retail transaction structure for reproducible RFM clustering.*

## Key Highlights & Results
- Cleaned 35 missing `CustomerID` rows and 20 negative-quantity cancellation rows before RFM aggregation.
- Optimal cluster count selected via **Elbow Method + Silhouette Score (K = 4, Silhouette = 0.541)**.
- **Champions (88 customers):** Recency ~21.6 days, Frequency ~17.5 orders — target with VIP early access & referral rewards.
- **Loyal Customers (157 customers):** Recency ~44.1 days, Frequency ~9.7 orders — upsell bundles & loyalty tiers.
- **Potential Loyalists (193 customers):** Recency ~41.6 days, Frequency ~4.1 orders — nurture with personalized onboarding offers.
- **At-Risk / Hibernating (161 customers):** Recency ~219.7 days, Frequency ~2.6 orders — launch win-back email/discount campaigns.

## Repository Contents
- `Customer_Segmentation_RFM_KMeans.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_elbow_silhouette.png`
- `outputs/02_cluster_scatter.png`
- `outputs/03_customers_per_segment.png`
- `outputs/04_rfm_heatmap.png`

## How to Run
```bash
python run_analysis.py
```
Or open `Customer_Segmentation_RFM_KMeans.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
