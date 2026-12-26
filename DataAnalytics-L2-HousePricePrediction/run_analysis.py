import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(BASE_DIR, "house_prices_dataset.csv")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

def generate_dataset(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    neighborhoods = ["Downtown", "Suburb_North", "Suburb_South", "Waterfront", "Industrial_Edge"]
    n_probs = [0.22, 0.28, 0.24, 0.12, 0.14]
    n_premium = {"Downtown": 85000, "Suburb_North": 35000, "Suburb_South": 25000, "Waterfront": 145000, "Industrial_Edge": -35000}

    conditions = ["Poor", "Fair", "Good", "Excellent"]
    c_premium = {"Poor": -45000, "Fair": 0, "Good": 35000, "Excellent": 75000}

    rows = []
    for i in range(n):
        area = int(np.clip(rng.normal(2100, 650), 650, 4800))
        bedrooms = int(np.clip(round(area / 620 + rng.normal(0, 0.6)), 1, 6))
        bathrooms = int(np.clip(round(bedrooms * 0.72 + rng.normal(0, 0.4)), 1, 5))
        age = int(np.clip(rng.exponential(22), 0, 95))
        garage = int(rng.choice([0, 1, 2, 3], p=[0.12, 0.30, 0.46, 0.12]))
        lot_size = int(np.clip(area * rng.uniform(1.8, 4.2), 1800, 18000))
        nbhd = rng.choice(neighborhoods, p=n_probs)
        cond = rng.choice(conditions, p=[0.10, 0.28, 0.42, 0.20])
        school_rating = int(np.clip(round(rng.normal(6.8, 1.8) + (1.2 if nbhd == "Waterfront" else 0)), 1, 10))
        pool = int(rng.choice([0, 1], p=[0.80, 0.20]))

        price = (
            65000
            + 135 * area
            + 18500 * bedrooms
            + 24000 * bathrooms
            - 1150 * age
            + 16000 * garage
            + 3.2 * lot_size
            + 12500 * school_rating
            + 28000 * pool
            + n_premium[nbhd]
            + c_premium[cond]
            + rng.normal(0, 28000)
        )
        price = round(float(max(price, 75000)), 0)
        rows.append({
            "House_ID": f"H{1001 + i}",
            "Area_SqFt": area,
            "Lot_Size_SqFt": lot_size,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "House_Age": age,
            "Garage_Cars": garage,
            "Has_Pool": pool,
            "School_Rating": school_rating,
            "Neighborhood": nbhd,
            "Condition": cond,
            "Price": price,
        })

    df = pd.DataFrame(rows)
    # Add small realistic missing values
    for col, cnt in [("Lot_Size_SqFt", 28), ("Garage_Cars", 15), ("School_Rating", 22)]:
        idx = rng.choice(df.index, size=cnt, replace=False)
        df.loc[idx, col] = np.nan
    df.to_csv(CSV_PATH, index=False)
    return df

def main():
    df = generate_dataset()
    print("=== INITIAL INSPECTION ===")
    print("Shape:", df.shape)
    print("Nulls:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print("\nTarget Price Summary:\n", df["Price"].describe().round(2))

    # Distribution of target price
    plt.figure(figsize=(8.5, 4.8))
    sns.histplot(df["Price"] / 1000, kde=True, color="#4c72b0", bins=35)
    plt.title("Distribution of House Prices ($ Thousands)", fontsize=13, fontweight="bold")
    plt.xlabel("Price ($K)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_price_distribution.png"))
    plt.close()

    # Handle missing values
    for col in ["Lot_Size_SqFt", "Garage_Cars", "School_Rating"]:
        df[col] = df[col].fillna(df[col].median())

    # Correlation heatmap (numerical)
    num_cols = ["Area_SqFt", "Lot_Size_SqFt", "Bedrooms", "Bathrooms", "House_Age", "Garage_Cars", "Has_Pool", "School_Rating", "Price"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Correlation Heatmap of Housing Features", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_correlation_heatmap.png"))
    plt.close()

    # One-hot encoding
    df_model = pd.get_dummies(df.drop(columns=["House_ID"]), columns=["Neighborhood", "Condition"], drop_first=True, dtype=float)
    X = df_model.drop(columns=["Price"])
    y = df_model["Price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=10)": Ridge(alpha=10.0),
        "Lasso (alpha=500)": Lasso(alpha=500.0, max_iter=10000),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results.append({"Model": name, "MAE": round(mae, 2), "MSE": round(mse, 2), "RMSE": round(rmse, 2), "R2_Score": round(r2, 4)})
        fitted[name] = (model, preds)

    res_df = pd.DataFrame(results)
    print("\n=== MODEL COMPARISON ===")
    print(res_df.to_string(index=False))
    res_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)

    # Actual vs Predicted & Residuals for Linear Regression
    lr_model, lr_preds = fitted["Linear Regression"]
    residuals = y_test - lr_preds

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].scatter(y_test / 1000, lr_preds / 1000, alpha=0.6, color="#1f77b4", edgecolors="white", linewidth=0.4)
    lims = [min(y_test.min(), lr_preds.min()) / 1000, max(y_test.max(), lr_preds.max()) / 1000]
    axes[0].plot(lims, lims, "r--", linewidth=2, label="Perfect Prediction")
    axes[0].set_title(f"Actual vs. Predicted Prices (R² = {res_df.loc[0, 'R2_Score']:.3f})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Actual Price ($K)")
    axes[0].set_ylabel("Predicted Price ($K)")
    axes[0].legend()

    axes[1].scatter(lr_preds / 1000, residuals / 1000, alpha=0.6, color="#55a868", edgecolors="white", linewidth=0.4)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.8)
    axes[1].set_title("Residual Plot (Linear Regression)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Price ($K)")
    axes[1].set_ylabel("Residual ($K)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_actual_vs_pred_residuals.png"))
    plt.close()

    # Coefficient analysis
    coef_df = pd.DataFrame({"Feature": X.columns, "Coefficient": lr_model.coef_}).sort_values("Coefficient")
    coef_df.to_csv(os.path.join(OUT_DIR, "feature_coefficients.csv"), index=False)
    print("\n=== TOP POSITIVE & NEGATIVE COEFFICIENTS ===")
    print(pd.concat([coef_df.head(4), coef_df.tail(5)]).to_string(index=False))

    plt.figure(figsize=(9.5, 6))
    colors = ["#c44e52" if c < 0 else "#4c72b0" for c in coef_df["Coefficient"]]
    plt.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Linear Regression Coefficients (Impact on Price $)", fontsize=12, fontweight="bold")
    plt.xlabel("Coefficient Value ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_feature_coefficients.png"))
    plt.close()
    print("ALL_CHARTS_SAVED")

if __name__ == "__main__":
    main()
