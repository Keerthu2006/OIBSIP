# Level 2 · Task 1 — Predicting House Prices with Linear Regression

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, scikit-learn (LinearRegression, Ridge, Lasso), matplotlib, seaborn

## Objective
Build and interpret an end-to-end linear regression pipeline (plus Ridge and Lasso regularization comparison) to predict residential house prices.

## Dataset
- house_prices_dataset.csv (1,500 properties, 12 features)
- *All coefficients and metrics are exported to `outputs/feature_coefficients.csv` and `outputs/model_comparison.csv`.*

## Key Highlights & Results
- Missing values imputed with medians; categorical features (`Neighborhood`, `Condition`) encoded with One-Hot Encoding (`drop_first=True`).
- **Linear Regression (Test Set):** MAE = **$21,740.81**, RMSE = **$28,341.51**, R² = **0.9670**.
- Compared against **Ridge (α=10, R²=0.9651)** and **Lasso (α=500, R²=0.9656)**.
- Residual plot shows homoscedastic random scatter centered at zero — confirming linearity assumptions hold.
- Top positive driver: **Waterfront location (+$56,718)** & **Bathrooms (+$25,845)**; strongest negative driver: **Industrial Edge (-$123,184)** & **Poor Condition (-$117,183)**.

## Repository Contents
- `House_Price_Prediction_Regression.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_price_distribution.png`
- `outputs/02_correlation_heatmap.png`
- `outputs/03_actual_vs_pred_residuals.png`
- `outputs/04_feature_coefficients.png`

## How to Run
```bash
python run_analysis.py
```
Or open `House_Price_Prediction_Regression.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
