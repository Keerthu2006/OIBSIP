import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
RAW_PATH = os.path.join(BASE_DIR, "messy_customer_data.csv")
CLEAN_PATH = os.path.join(BASE_DIR, "cleaned_customer_data.csv")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

def generate_messy_dataset(n=1200, seed=42):
    rng = np.random.default_rng(seed)
    genders_messy = ["Male", "male", "M", "Female", "female", "F", "FEMALE", "male "]
    cities_messy = ["Mumbai", "mumbai", "MUMBAI", "Delhi", "New Delhi", "delhi ", "Bengaluru", "Bangalore", "Chennai", "chennai"]
    names = ["Aarav", "Diya", "Rohan", "Priya", "Vikram", "Ananya", "Karthik", "Sneha", "Arjun", "Meera"]
    surnames = ["Sharma", "Patel", "Reddy", "Nair", "Verma", "Iyer", "Gupta", "Rao"]

    rows = []
    for i in range(n):
        age = int(np.clip(rng.normal(34, 11), 18, 70))
        income = round(float(np.clip(rng.normal(62000, 18000), 18000, 140000)), 2)
        spend = round(float(np.clip(rng.normal(1850, 620), 100, 4200)), 2)
        date_val = pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 720)))
        fmt = rng.choice(["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y"], p=[0.6, 0.25, 0.15])
        rows.append({
            "Customer_ID": float(1000 + i),  # wrong dtype (float instead of str/int)
            "Full_Name": f" {rng.choice(names)} {rng.choice(surnames)} " if rng.random() < 0.25 else f"{rng.choice(names)} {rng.choice(surnames)}",
            "Gender": rng.choice(genders_messy),
            "Age": age,
            "City": rng.choice(cities_messy),
            "Annual_Income": f"${income:,.2f}" if rng.random() < 0.35 else str(income),
            "Total_Spend": spend,
            "Signup_Date": date_val.strftime(fmt),
            "Loyalty_Member": rng.choice(["Yes", "yes", "Y", "No", "no", "N", "true", "false"]),
        })

    df = pd.DataFrame(rows)
    # Inject nulls
    for col, cnt in [("Age", 65), ("Annual_Income", 80), ("City", 45), ("Gender", 30), ("Total_Spend", 40)]:
        idx = rng.choice(df.index, size=cnt, replace=False)
        df.loc[idx, col] = np.nan

    # Inject value range anomalies & outliers
    anom_age = rng.choice(df.dropna(subset=["Age"]).index, size=12, replace=False)
    df.loc[anom_age[:6], "Age"] = -5
    df.loc[anom_age[6:], "Age"] = 145
    anom_spend = rng.choice(df.dropna(subset=["Total_Spend"]).index, size=15, replace=False)
    df.loc[anom_spend, "Total_Spend"] = rng.uniform(9500, 18000, size=15).round(2)

    # Inject exact duplicates
    dups = df.sample(n=45, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(RAW_PATH, index=False)
    return df

def iqr_outliers(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return low, high, ((s < low) | (s > high)).sum()

def main():
    raw = generate_messy_dataset()
    print("=== BEFORE CLEANING: DATA QUALITY REPORT ===")
    before_rows = len(raw)
    before_dups = int(raw.duplicated().sum())
    before_nulls = int(raw.isnull().sum().sum())
    print(f"Rows: {before_rows}, Duplicates: {before_dups}, Total Nulls: {before_nulls}")
    print("\nNulls per column:\n", raw.isnull().sum())
    print("\nDtypes:\n", raw.dtypes)
    print("\nUnique Gender values:", sorted(raw["Gender"].dropna().unique().tolist()))
    print("Unique City values:", sorted(raw["City"].dropna().unique().tolist()))

    # Save before-cleaning missing value plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    null_before = raw.isnull().sum()
    sns.barplot(x=null_before.index, y=null_before.values, ax=axes[0], color="#c44e52")
    axes[0].set_title("Missing Values per Column (BEFORE Cleaning)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Null Count")
    axes[0].tick_params(axis="x", rotation=35)

    # Cleaning pipeline
    df = raw.copy()

    # 1. Remove exact duplicates
    df = df.drop_duplicates().reset_index(drop=True)
    removed_dups = before_rows - len(df)

    # 2. Data type & whitespace corrections
    df["Customer_ID"] = df["Customer_ID"].astype(int).astype(str)
    df["Full_Name"] = df["Full_Name"].astype(str).str.strip().str.title()
    df["Annual_Income"] = (
        df["Annual_Income"].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    df["Annual_Income"] = pd.to_numeric(df["Annual_Income"], errors="coerce")
    df["Signup_Date"] = pd.to_datetime(df["Signup_Date"], format="mixed", dayfirst=False, errors="coerce")

    # 3. Standardize categorical strings
    gender_map = {"m": "Male", "male": "Male", "f": "Female", "female": "Female"}
    df["Gender"] = df["Gender"].astype(str).str.strip().str.lower().map(gender_map)

    city_map = {
        "mumbai": "Mumbai",
        "delhi": "New Delhi",
        "new delhi": "New Delhi",
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "chennai": "Chennai",
    }
    df["City"] = df["City"].astype(str).str.strip().str.lower().map(city_map)

    loyal_map = {"yes": "Yes", "y": "Yes", "true": "Yes", "no": "No", "n": "No", "false": "No"}
    df["Loyalty_Member"] = df["Loyalty_Member"].astype(str).str.strip().str.lower().map(loyal_map)

    # 4. Fix impossible Age values before imputation
    df.loc[(df["Age"] < 18) | (df["Age"] > 100), "Age"] = np.nan

    # 5. Missing value imputation (justified strategies)
    df["Age"] = df["Age"].fillna(df["Age"].median()).round(0).astype(int)
    df["Annual_Income"] = df["Annual_Income"].fillna(df["Annual_Income"].median()).round(2)
    df["Total_Spend"] = df["Total_Spend"].fillna(df["Total_Spend"].median()).round(2)
    df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
    df["City"] = df["City"].fillna(df["City"].mode()[0])
    df["Signup_Date"] = df["Signup_Date"].fillna(df["Signup_Date"].mode()[0])

    # 6. Outlier detection & Winsorization (capping via IQR)
    low_spend, high_spend, n_out_spend = iqr_outliers(df["Total_Spend"])
    low_inc, high_inc, n_out_inc = iqr_outliers(df["Annual_Income"])

    raw_spend_for_plot = df["Total_Spend"].copy()
    df["Total_Spend"] = df["Total_Spend"].clip(lower=low_spend, upper=high_spend).round(2)
    df["Annual_Income"] = df["Annual_Income"].clip(lower=low_inc, upper=high_inc).round(2)

    # Plot after-cleaning nulls (all zero)
    null_after = df.isnull().sum()
    sns.barplot(x=null_after.index, y=null_after.values, ax=axes[1], color="#55a868")
    axes[1].set_title("Missing Values per Column (AFTER Cleaning)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Null Count")
    axes[1].set_ylim(0, max(10, null_before.max()))
    axes[1].tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_missing_values_before_after.png"))
    plt.close()

    # Boxplot comparison for Total_Spend outliers
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(x=raw_spend_for_plot, ax=axes[0], color="#dd8452")
    axes[0].set_title(f"Total Spend BEFORE Outlier Capping ({n_out_spend} IQR outliers)", fontsize=11, fontweight="bold")
    sns.boxplot(x=df["Total_Spend"], ax=axes[1], color="#4c72b0")
    axes[1].set_title("Total Spend AFTER IQR Capping", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_outliers_before_after.png"))
    plt.close()

    # Category standardization chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    raw_g = raw["Gender"].fillna("Missing").value_counts()
    sns.barplot(y=raw_g.index, x=raw_g.values, ax=axes[0], color="#c44e52")
    axes[0].set_title("Gender Values BEFORE Standardization", fontsize=11, fontweight="bold")
    clean_g = df["Gender"].value_counts()
    sns.barplot(y=clean_g.index, x=clean_g.values, ax=axes[1], color="#55a868")
    axes[1].set_title("Gender Values AFTER Standardization", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_gender_standardization.png"))
    plt.close()

    # Before vs After summary table
    summary = pd.DataFrame({
        "Metric": [
            "Row Count",
            "Duplicate Rows",
            "Total Missing Values",
            "Unique Gender Labels",
            "Unique City Labels",
            "Age Range Violations (<18 or >100)",
            "Total_Spend IQR Outliers",
            "Customer_ID dtype",
            "Annual_Income dtype",
            "Signup_Date dtype",
        ],
        "Before Cleaning": [
            before_rows,
            before_dups,
            before_nulls,
            raw["Gender"].nunique(dropna=True),
            raw["City"].nunique(dropna=True),
            int(((raw["Age"] < 18) | (raw["Age"] > 100)).sum()),
            n_out_spend,
            str(raw["Customer_ID"].dtype),
            str(raw["Annual_Income"].dtype),
            str(raw["Signup_Date"].dtype),
        ],
        "After Cleaning": [
            len(df),
            int(df.duplicated().sum()),
            int(df.isnull().sum().sum()),
            df["Gender"].nunique(),
            df["City"].nunique(),
            int(((df["Age"] < 18) | (df["Age"] > 100)).sum()),
            int(iqr_outliers(df["Total_Spend"])[2]),
            str(df["Customer_ID"].dtype),
            str(df["Annual_Income"].dtype),
            str(df["Signup_Date"].dtype),
        ],
    })
    print("\n=== BEFORE vs. AFTER SUMMARY ===")
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(OUT_DIR, "before_after_summary.csv"), index=False)
    df.to_csv(CLEAN_PATH, index=False)
    print("\nCLEANED_DATA_SAVED:", CLEAN_PATH)

if __name__ == "__main__":
    main()
