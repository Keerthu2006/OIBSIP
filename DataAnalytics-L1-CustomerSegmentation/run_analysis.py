import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(BASE_DIR, "ecommerce_customer_transactions.csv")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

def generate_dataset(n_customers=600, seed=42):
    rng = np.random.default_rng(seed)
    ref_date = pd.Timestamp("2025-01-01")
    rows = []
    # Create 4 underlying behavioral archetypes
    archetypes = [
        ("Champions", 0.20, (5, 45), (10, 22), (85, 220)),
        ("Loyal", 0.28, (25, 90), (5, 11), (55, 140)),
        ("Potential", 0.27, (15, 70), (2, 5), (35, 95)),
        ("AtRisk", 0.25, (140, 320), (1, 4), (25, 80)),
    ]
    probs = [a[1] for a in archetypes]
    inv_no = 500001
    for c in range(n_customers):
        cust_id = f"C{10001 + c}"
        idx = rng.choice(len(archetypes), p=probs)
        _, _, rec_rng, freq_rng, mon_rng = archetypes[idx]
        n_orders = int(rng.integers(freq_rng[0], freq_rng[1] + 1))
        min_rec = int(rng.integers(rec_rng[0], rec_rng[1] + 1))
        country = rng.choice(["India", "United Kingdom", "United States", "Germany", "Australia"], p=[0.42, 0.22, 0.20, 0.10, 0.06])
        for o in range(n_orders):
            days_ago = min_rec + int(rng.integers(0, 220)) if o > 0 else min_rec
            inv_date = ref_date - pd.Timedelta(days=days_ago)
            qty = int(rng.integers(1, 7))
            unit_price = round(float(np.clip(rng.normal(mon_rng[0] / 3 + (mon_rng[1] - mon_rng[0]) / 4, 15), 8, 250)), 2)
            rows.append({
                "InvoiceNo": f"INV{inv_no}",
                "CustomerID": cust_id,
                "InvoiceDate": inv_date.strftime("%Y-%m-%d"),
                "Quantity": qty,
                "UnitPrice": unit_price,
                "Country": country,
            })
            inv_no += 1

    df = pd.DataFrame(rows)
    # Add a few realistic missing CustomerIDs and negative/cancelled quantities
    drop_idx = rng.choice(df.index, size=35, replace=False)
    df.loc[drop_idx, "CustomerID"] = np.nan
    cancel_idx = rng.choice(df.index.difference(drop_idx), size=20, replace=False)
    df.loc[cancel_idx, "Quantity"] = -1 * df.loc[cancel_idx, "Quantity"]
    df.to_csv(CSV_PATH, index=False)
    return df

def main():
    df = generate_dataset()
    print("=== RAW DATA INSPECTION ===")
    print("Raw shape:", df.shape)
    print("Nulls:\n", df.isnull().sum())
    print("Negative quantities (cancellations):", (df["Quantity"] <= 0).sum())

    # Clean data
    df_clean = df.dropna(subset=["CustomerID"]).copy()
    df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["UnitPrice"] > 0)]
    df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"])
    df_clean["TotalAmount"] = df_clean["Quantity"] * df_clean["UnitPrice"]
    print("Cleaned shape:", df_clean.shape)

    # RFM computation
    ref_date = df_clean["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df_clean.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (ref_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalAmount", "sum"),
    ).reset_index()
    rfm["AvgOrderValue"] = rfm["Monetary"] / rfm["Frequency"]

    print("\n=== RFM DESCRIPTIVE STATISTICS ===")
    print(rfm[["Recency", "Frequency", "Monetary", "AvgOrderValue"]].describe().round(2))

    # Scale RFM features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

    # Elbow Method + Silhouette Score
    ks = range(2, 10)
    inertias = []
    sil_scores = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(list(ks), inertias, marker="o", linewidth=2.2, color="#1f77b4")
    axes[0].axvline(4, color="red", linestyle="--", label="Optimal K = 4")
    axes[0].set_title("Elbow Method for Optimal K", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].legend()

    axes[1].plot(list(ks), sil_scores, marker="s", linewidth=2.2, color="#2ca02c")
    axes[1].axvline(4, color="red", linestyle="--", label="K = 4")
    axes[1].set_title("Silhouette Score by Number of Clusters", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_elbow_silhouette.png"))
    plt.close()

    # Final K-Means (K=4)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    # Profile clusters & assign meaningful business names
    profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary", "AvgOrderValue"]].mean().round(2)
    profile["Count"] = rfm["Cluster"].value_counts().sort_index()

    # Rank clusters cleanly for semantic labels
    label_map = {}
    sorted_by_mon = profile.sort_values("Monetary", ascending=False).index.tolist()
    sorted_by_rec = profile.sort_values("Recency", ascending=False).index.tolist()
    label_map[sorted_by_mon[0]] = "Champions"
    at_risk = sorted_by_rec[0] if sorted_by_rec[0] != sorted_by_mon[0] else sorted_by_rec[1]
    label_map[at_risk] = "At-Risk / Hibernating"
    remaining = [c for c in profile.index if c not in label_map]
    remaining_sorted = profile.loc[remaining].sort_values("Frequency", ascending=False).index.tolist()
    label_map[remaining_sorted[0]] = "Loyal Customers"
    label_map[remaining_sorted[1]] = "Potential Loyalists"

    rfm["Segment"] = rfm["Cluster"].map(label_map)
    profile["Segment"] = profile.index.map(label_map)
    print("\n=== CLUSTER PROFILES ===")
    print(profile.sort_values("Monetary", ascending=False))
    profile.to_csv(os.path.join(OUT_DIR, "cluster_profiles.csv"))
    rfm.to_csv(os.path.join(OUT_DIR, "customer_segments.csv"), index=False)

    # Scatter plots (2 feature combinations)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.scatterplot(data=rfm, x="Recency", y="Monetary", hue="Segment", palette="Set1", alpha=0.8, s=55, ax=axes[0])
    axes[0].set_title("Customer Segments: Recency vs. Monetary", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Recency (Days Since Last Purchase)")
    axes[0].set_ylabel("Monetary Value ($)")

    sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Segment", palette="Set1", alpha=0.8, s=55, ax=axes[1])
    axes[1].set_title("Customer Segments: Frequency vs. Monetary", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Frequency (Number of Orders)")
    axes[1].set_ylabel("Monetary Value ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_cluster_scatter.png"))
    plt.close()

    # Bar chart: Customers per cluster
    plt.figure(figsize=(8.5, 5))
    seg_counts = rfm["Segment"].value_counts()
    sns.barplot(x=seg_counts.index, y=seg_counts.values, hue=seg_counts.index, palette="viridis", legend=False)
    plt.title("Number of Customers per Segment", fontsize=13, fontweight="bold")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=15)
    for i, v in enumerate(seg_counts.values):
        plt.text(i, v + 4, f"{v} ({v/len(rfm)*100:.1f}%)", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_customers_per_segment.png"))
    plt.close()

    # Normalized RFM heatmap
    seg_means = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean()
    seg_norm = (seg_means - seg_means.min()) / (seg_means.max() - seg_means.min())
    plt.figure(figsize=(7.5, 4.5))
    sns.heatmap(seg_norm, annot=seg_means.round(1), fmt=".1f", cmap="YlGnBu", linewidths=0.5)
    plt.title("RFM Profile Heatmap by Segment (Annotated: Raw Means)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_rfm_heatmap.png"))
    plt.close()

    print(f"\nOptimal K=4 Silhouette Score: {sil_scores[list(ks).index(4)]:.3f}")
    print("ALL_CHARTS_SAVED")

if __name__ == "__main__":
    main()
