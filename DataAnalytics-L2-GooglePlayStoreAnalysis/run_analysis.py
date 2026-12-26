import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import plotly.express as px

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
APPS_PATH = os.path.join(BASE_DIR, "googleplaystore.csv")
REV_PATH = os.path.join(BASE_DIR, "googleplaystore_user_reviews.csv")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

def generate_datasets(n_apps=1200, seed=42):
    rng = np.random.default_rng(seed)
    categories = ["GAME", "FAMILY", "TOOLS", "PRODUCTIVITY", "FINANCE", "HEALTH_AND_FITNESS", "EDUCATION", "SOCIAL", "SHOPPING", "PHOTOGRAPHY"]
    cat_p = [0.18, 0.16, 0.11, 0.09, 0.08, 0.09, 0.08, 0.07, 0.07, 0.07]
    install_tiers = ["1,000+", "10,000+", "50,000+", "100,000+", "500,000+", "1,000,000+", "5,000,000+", "10,000,000+", "50,000,000+"]
    tier_p = [0.08, 0.16, 0.12, 0.20, 0.12, 0.14, 0.08, 0.07, 0.03]

    apps = []
    for i in range(n_apps):
        cat = rng.choice(categories, p=cat_p)
        app_type = rng.choice(["Free", "Paid"], p=[0.88, 0.12])
        price = "$0" if app_type == "Free" else f"${rng.choice([0.99, 1.99, 2.99, 3.99, 4.99, 6.99, 9.99, 14.99], p=[0.22,0.22,0.18,0.12,0.10,0.06,0.06,0.04]):.2f}"
        base_rating = 4.35 if cat in ("EDUCATION", "HEALTH_AND_FITNESS") else (4.05 if cat in ("FINANCE", "TOOLS") else 4.20)
        rating = round(float(np.clip(rng.normal(base_rating, 0.45), 1.5, 5.0)), 1)
        size_mb = round(float(np.clip(rng.lognormal(3.1, 0.7), 2.5, 98.0)), 1)
        size_str = f"{size_mb}M" if rng.random() > 0.06 else "Varies with device"
        installs = rng.choice(install_tiers, p=tier_p)
        apps.append({
            "App": f"{cat.title().replace('_', ' ')} App {i+1}",
            "Category": cat,
            "Rating": rating,
            "Reviews": int(np.clip(rng.lognormal(8.2, 2.1), 5, 5000000)),
            "Size": size_str,
            "Installs": installs,
            "Type": app_type,
            "Price": price,
            "Content Rating": rng.choice(["Everyone", "Teen", "Everyone 10+", "Mature 17+"], p=[0.74, 0.15, 0.07, 0.04]),
        })

    apps_df = pd.DataFrame(apps)
    null_idx = rng.choice(apps_df.index, size=48, replace=False)
    apps_df.loc[null_idx, "Rating"] = np.nan
    # Add 25 duplicates
    apps_df = pd.concat([apps_df, apps_df.sample(n=25, random_state=seed)], ignore_index=True)
    apps_df.to_csv(APPS_PATH, index=False)

    # Generate user reviews
    pos_r = [
        "Love this app! Very smooth, clean interface and super useful.",
        "Amazing features and reliable performance. Five stars!",
        "Best app in this category, easy to use and fast updates.",
        "Great experience overall, highly recommend to everyone.",
    ]
    neg_r = [
        "Terrible update, app crashes constantly and freezes my phone.",
        "Too many annoying ads and poor customer support. Very disappointed.",
        "Worst experience! Slow loading and buggy interface.",
        "Disappointing and unreliable after the latest release.",
    ]
    neu_r = [
        "It is okay, works as expected for basic daily tasks.",
        "Decent app, average design with standard features.",
        "Fine for occasional use, nothing special so far.",
    ]

    rev_rows = []
    sample_apps = apps_df.drop_duplicates(subset=["App"]).sample(n=250, random_state=seed)
    for _, row in sample_apps.iterrows():
        n_rev = int(rng.integers(3, 8))
        pos_bias = 0.62 if row["Category"] in ("EDUCATION", "HEALTH_AND_FITNESS", "PHOTOGRAPHY") else (0.40 if row["Category"] in ("FINANCE", "TOOLS") else 0.50)
        rem = 1.0 - pos_bias
        probs = [pos_bias, rem * 0.55, rem * 0.45]
        for _ in range(n_rev):
            grp = rng.choice(["pos", "neg", "neu"], p=probs)
            text = rng.choice(pos_r if grp == "pos" else (neg_r if grp == "neg" else neu_r))
            rev_rows.append({"App": row["App"], "Translated_Review": text})

    rev_df = pd.DataFrame(rev_rows)
    rev_df.to_csv(REV_PATH, index=False)
    return apps_df, rev_df

def clean_size(val):
    if isinstance(val, str):
        if val.endswith("M"):
            return float(val[:-1])
        if val.endswith("k"):
            return float(val[:-1]) / 1024.0
    return np.nan

def main():
    apps_raw, rev_raw = generate_datasets()
    print(f"Raw Apps: {apps_raw.shape} | Raw Reviews: {rev_raw.shape}")

    # Data Cleaning
    df = apps_raw.drop_duplicates(subset=["App"]).copy()
    df["Installs"] = df["Installs"].astype(str).str.replace("+", "", regex=False).str.replace(",", "", regex=False).astype(float)
    df["Price"] = df["Price"].astype(str).str.replace("$", "", regex=False).astype(float)
    df["Size_MB"] = df["Size"].apply(clean_size)
    df["Rating"] = df["Rating"].fillna(df["Rating"].median())
    df["Size_MB"] = df["Size_MB"].fillna(df["Size_MB"].median())
    df["Est_Revenue"] = df["Installs"] * df["Price"]
    print(f"Cleaned Unique Apps: {df.shape}")

    # 1. Category Distribution
    cat_counts = df["Category"].value_counts()
    plt.figure(figsize=(10, 5.2))
    sns.barplot(y=cat_counts.index, x=cat_counts.values, hue=cat_counts.index, palette="viridis", legend=False)
    plt.title("App Distribution Across Google Play Categories", fontsize=13, fontweight="bold")
    plt.xlabel("Number of Apps")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_category_distribution.png"))
    plt.close()

    # 2. Ratings Distribution & Avg Rating by Category
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df["Rating"], bins=20, kde=True, ax=axes[0], color="#4c72b0")
    axes[0].axvline(df["Rating"].mean(), color="red", linestyle="--", label=f"Mean = {df['Rating'].mean():.2f}")
    axes[0].set_title("Distribution of App Ratings", fontsize=12, fontweight="bold")
    axes[0].legend()

    avg_r = df.groupby("Category")["Rating"].mean().sort_values()
    avg_r.plot(kind="barh", ax=axes[1], color="#55a868")
    axes[1].set_title("Average Rating by Category", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Average Rating")
    axes[1].set_xlim(3.5, 4.6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_ratings_analysis.png"))
    plt.close()

    # 3. Size vs Installs (log scale)
    plt.figure(figsize=(8.5, 5))
    sns.scatterplot(data=df, x="Size_MB", y="Installs", hue="Type", alpha=0.65, palette=["#4c72b0", "#dd8452"])
    plt.yscale("log")
    plt.title("App Size (MB) vs. Number of Installs (Log Scale)", fontsize=12, fontweight="bold")
    plt.xlabel("App Size (MB)")
    plt.ylabel("Installs (log scale)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_size_vs_installs.png"))
    plt.close()

    # 4. Pricing Analysis
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    type_counts = df["Type"].value_counts()
    axes[0].pie(type_counts.values, labels=type_counts.index, autopct="%1.1f%%", colors=["#4c72b0", "#dd8452"], startangle=90)
    axes[0].set_title("Free vs. Paid Apps", fontsize=12, fontweight="bold")

    paid = df[df["Price"] > 0]
    sns.histplot(paid["Price"], bins=12, ax=axes[1], color="#dd8452")
    axes[1].set_title("Price Distribution (Paid Apps)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Price ($)")

    rev_cat = df.groupby("Category")["Est_Revenue"].sum().sort_values(ascending=False).head(8) / 1e6
    sns.barplot(x=rev_cat.values, y=rev_cat.index, ax=axes[2], hue=rev_cat.index, palette="magma", legend=False)
    axes[2].set_title("Estimated Revenue by Category ($M)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Est. Revenue ($ Millions)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_pricing_revenue.png"))
    plt.close()

    # 5. Sentiment Analysis on User Reviews via TextBlob
    rev_clean = rev_raw.dropna(subset=["Translated_Review"]).copy()
    def get_sent(text):
        pol = TextBlob(str(text)).sentiment.polarity
        if pol > 0.1:
            return "Positive"
        elif pol < -0.1:
            return "Negative"
        return "Neutral"

    rev_clean["Sentiment"] = rev_clean["Translated_Review"].apply(get_sent)
    merged = rev_clean.merge(df[["App", "Category"]], on="App", how="inner")

    sent_cat = pd.crosstab(merged["Category"], merged["Sentiment"], normalize="index") * 100
    sent_cat = sent_cat.sort_values("Positive", ascending=True)
    sent_cat.plot(kind="barh", stacked=True, figsize=(10, 5.5), color=["#c44e52", "#dd8452", "#55a868"])
    plt.title("User Review Sentiment Distribution by Category (%)", fontsize=13, fontweight="bold")
    plt.xlabel("Percentage of Reviews")
    plt.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_sentiment_by_category.png"))
    plt.close()

    # 6. Interactive Plotly Chart
    cat_summary = df.groupby("Category").agg(
        App_Count=("App", "count"),
        Avg_Rating=("Rating", "mean"),
        Total_Installs=("Installs", "sum"),
        Est_Revenue=("Est_Revenue", "sum"),
    ).reset_index()
    fig = px.scatter(
        cat_summary, x="App_Count", y="Avg_Rating", size="Total_Installs", color="Category",
        hover_data=["Est_Revenue"], title="Interactive Google Play Category Explorer"
    )
    fig.write_html(os.path.join(OUT_DIR, "06_interactive_category_explorer.html"))

    print("\n=== SUMMARY ===")
    print(f"Most Saturated Category: {cat_counts.index[0]} ({cat_counts.iloc[0]} apps)")
    print(f"Highest Rated Category: {avg_r.index[-1]} ({avg_r.iloc[-1]:.2f})")
    print(f"Top Revenue Category: {rev_cat.index[0]} (${rev_cat.iloc[0]:.2f}M)")
    print(f"Overall Review Sentiment:\n{(rev_clean['Sentiment'].value_counts(normalize=True)*100).round(2)}")
    print("ALL_CHARTS_SAVED")

if __name__ == "__main__":
    main()
