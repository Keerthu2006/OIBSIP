import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(BASE_DIR, "retail_sales_dataset.csv")

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

def generate_dataset(n=2500, seed=42):
    rng = np.random.default_rng(seed)
    products = {
        "Electronics": [("Wireless Headphones", 120), ("Smartwatch", 199), ("Bluetooth Speaker", 75), ("USB-C Hub", 45)],
        "Clothing": [("Denim Jacket", 85), ("Cotton T-Shirt", 25), ("Running Shoes", 110)],
        "Beauty": [("Vitamin C Serum", 38), ("Moisturizer Cream", 42), ("Lipstick Set", 30)],
        "Home & Kitchen": [("Coffee Maker", 95), ("Air Fryer", 130), ("Ceramic Mug Set", 28)],
        "Sports": [("Yoga Mat", 35), ("Dumbbell Set", 80)],
    }
    cat_probs = [0.28, 0.24, 0.18, 0.18, 0.12]
    categories = list(products.keys())

    # Generate dates across 2023-2024 with Q4 holiday surge
    months = np.arange(1, 25)
    month_weights = np.array([
        0.75, 0.72, 0.85, 0.90, 0.95, 1.00, 0.98, 1.02, 1.05, 1.15, 1.45, 1.75,
        0.80, 0.78, 0.92, 0.96, 1.02, 1.08, 1.05, 1.12, 1.18, 1.25, 1.60, 1.90
    ])
    month_weights /= month_weights.sum()
    chosen_months = rng.choice(months, size=n, p=month_weights)
    dates = []
    for m in chosen_months:
        year = 2023 if m <= 12 else 2024
        mo = m if m <= 12 else m - 12
        day = int(rng.integers(1, 29))
        dates.append(pd.Timestamp(year=year, month=mo, day=day))

    rows = []
    genders = ["Female", "Male", "Non-Binary"]
    gender_probs = [0.51, 0.46, 0.03]
    payments = ["Credit Card", "UPI / Digital Wallet", "Debit Card", "Cash"]
    pay_probs = [0.38, 0.32, 0.20, 0.10]
    regions = ["North", "South", "East", "West"]

    for i in range(n):
        cat = rng.choice(categories, p=cat_probs)
        prod_name, base_price = products[cat][rng.integers(0, len(products[cat]))]
        price = round(base_price * rng.uniform(0.92, 1.08), 2)
        age = int(np.clip(rng.normal(36, 12), 18, 72))
        gender = rng.choice(genders, p=gender_probs)
        qty = int(rng.choice([1, 2, 3, 4, 5], p=[0.42, 0.28, 0.15, 0.10, 0.05]))
        discount_pct = float(rng.choice([0, 5, 10, 15, 20], p=[0.45, 0.20, 0.20, 0.10, 0.05]))
        total = round(price * qty * (1 - discount_pct / 100.0), 2)
        rating = round(float(np.clip(rng.normal(4.15 - 0.015 * discount_pct + (0.15 if cat == "Electronics" else 0), 0.65), 1.0, 5.0)), 1)

        rows.append({
            "Transaction_ID": f"TXN{100001 + i}",
            "Date": dates[i].strftime("%Y-%m-%d"),
            "Customer_ID": f"CUST{int(rng.integers(1001, 1851))}",
            "Gender": gender,
            "Age": age,
            "Region": rng.choice(regions, p=[0.27, 0.25, 0.22, 0.26]),
            "Product_Category": cat,
            "Product_Name": prod_name,
            "Quantity": qty,
            "Unit_Price": price,
            "Discount_Pct": discount_pct,
            "Total_Amount": total,
            "Payment_Method": rng.choice(payments, p=pay_probs),
            "Customer_Rating": rating,
        })

    df = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    # Introduce a small realistic set of missing ratings (optional minor nulls)
    null_idx = rng.choice(df.index, size=18, replace=False)
    df.loc[null_idx, "Customer_Rating"] = np.nan
    df.to_csv(CSV_PATH, index=False)
    return df

def main():
    df = generate_dataset()
    df["Date"] = pd.to_datetime(df["Date"])
    print("=== INITIAL INSPECTION ===")
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nNull values:\n", df.isnull().sum())

    num_cols = ["Age", "Quantity", "Unit_Price", "Discount_Pct", "Total_Amount", "Customer_Rating"]
    print("\n=== DESCRIPTIVE STATISTICS ===")
    stats = pd.DataFrame({
        "Mean": df[num_cols].mean(),
        "Median": df[num_cols].median(),
        "Mode": df[num_cols].mode().iloc[0],
        "Std_Dev": df[num_cols].std(),
        "Min": df[num_cols].min(),
        "Max": df[num_cols].max(),
    }).round(2)
    print(stats)
    stats.to_csv(os.path.join(OUT_DIR, "descriptive_stats.csv"))

    # 1. Monthly & Quarterly Sales Trends
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
    df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)

    monthly = df.groupby("YearMonth")["Total_Amount"].sum().reset_index()
    quarterly = df.groupby("Quarter")["Total_Amount"].sum().reset_index()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(monthly["YearMonth"], monthly["Total_Amount"], marker="o", linewidth=2.2, color="#1f77b4")
    axes[0].set_title("Monthly Retail Sales Trend (2023–2024)", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Total Revenue ($)")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(alpha=0.3)

    axes[1].plot(quarterly["Quarter"], quarterly["Total_Amount"], marker="s", linewidth=2.5, color="#2ca02c")
    axes[1].set_title("Quarterly Retail Sales Trend (2023–2024)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Total Revenue ($)")
    axes[1].set_xlabel("Quarter")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_time_series_sales.png"))
    plt.close()

    # 2. Customer Demographics
    bins = [17, 25, 35, 45, 55, 75]
    labels = ["18–25", "26–35", "36–45", "46–55", "56+"]
    df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    age_counts = df["Age_Group"].value_counts().sort_index()
    sns.barplot(x=age_counts.index, y=age_counts.values, ax=axes[0], hue=age_counts.index, palette="Blues_d", legend=False)
    axes[0].set_title("Customer Distribution by Age Group", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age Group")
    axes[0].set_ylabel("Number of Transactions")
    for i, v in enumerate(age_counts.values):
        axes[0].text(i, v + 10, str(v), ha="center", fontweight="bold")

    gender_counts = df["Gender"].value_counts()
    axes[1].pie(gender_counts.values, labels=gender_counts.index, autopct="%1.1f%%", startangle=140, colors=["#4c72b0", "#55a868", "#c44e52"])
    axes[1].set_title("Transaction Breakdown by Gender", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_customer_demographics.png"))
    plt.close()

    # 3. Product Analysis: Top 10 Best-Selling & Revenue by Category
    top10_prod = df.groupby("Product_Name")["Quantity"].sum().sort_values(ascending=False).head(10)
    cat_rev = df.groupby("Product_Category")["Total_Amount"].sum().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(y=top10_prod.index, x=top10_prod.values, ax=axes[0], hue=top10_prod.index, palette="viridis", legend=False)
    axes[0].set_title("Top 10 Best-Selling Products (Units Sold)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Total Units Sold")
    axes[0].set_ylabel("")

    sns.barplot(x=cat_rev.index, y=cat_rev.values, ax=axes[1], hue=cat_rev.index, palette="magma", legend=False)
    axes[1].set_title("Total Revenue by Product Category", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Product Category")
    axes[1].set_ylabel("Revenue ($)")
    axes[1].tick_params(axis="x", rotation=20)
    for i, v in enumerate(cat_rev.values):
        axes[1].text(i, v + 2500, f"${v:,.0f}", ha="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_product_analysis.png"))
    plt.close()

    # 4. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5)
    plt.title("Correlation Matrix of Numerical Variables", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_correlation_heatmap.png"))
    plt.close()

    # 5. Non-obvious insight: Average Order Value by Category & Age Group + Discount vs Rating
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    pivot = df.pivot_table(index="Age_Group", columns="Product_Category", values="Total_Amount", aggfunc="mean", observed=False)
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=axes[0])
    axes[0].set_title("Avg Order Value ($) by Age Group & Category", fontsize=12, fontweight="bold")

    pay_rev = df.groupby("Payment_Method")["Total_Amount"].agg(["count", "mean"]).sort_values("mean", ascending=False)
    sns.barplot(x=pay_rev.index, y=pay_rev["mean"], ax=axes[1], hue=pay_rev.index, palette="Set2", legend=False)
    axes[1].set_title("Average Transaction Value by Payment Method", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Mean Total Amount ($)")
    axes[1].tick_params(axis="x", rotation=15)
    for i, v in enumerate(pay_rev["mean"].values):
        axes[1].text(i, v + 3, f"${v:,.1f}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_aov_insights.png"))
    plt.close()

    # Print key findings summary
    print("\n=== KEY METRICS ===")
    print(f"Total Revenue: ${df['Total_Amount'].sum():,.2f}")
    print(f"Total Units Sold: {df['Quantity'].sum():,}")
    print(f"Average Order Value: ${df['Total_Amount'].mean():,.2f}")
    print(f"Peak Month: {monthly.loc[monthly['Total_Amount'].idxmax(), 'YearMonth']} (${monthly['Total_Amount'].max():,.2f})")
    print(f"Top Category: {cat_rev.index[0]} (${cat_rev.iloc[0]:,.2f})")
    print(f"Top Product: {top10_prod.index[0]} ({top10_prod.iloc[0]:,} units)")
    print("ALL_CHARTS_SAVED")

if __name__ == "__main__":
    main()
