import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(BASE_DIR, "credit_card_fraud.csv")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

def custom_smote(X, y, target_ratio=0.25, k_neighbors=5, random_state=42):
    """Pure scikit-learn/numpy SMOTE implementation (creates synthetic minority samples)."""
    rng = np.random.default_rng(random_state)
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    X_min = X_arr[y_arr == 1]
    n_maj = int((y_arr == 0).sum())
    n_min = len(X_min)
    n_target_min = int(n_maj * target_ratio)
    n_syn = max(0, n_target_min - n_min)
    if n_syn == 0:
        return X_arr, y_arr

    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, n_min)).fit(X_min)
    _, indices = nn.kneighbors(X_min)

    syn_samples = []
    for _ in range(n_syn):
        i = int(rng.integers(0, n_min))
        neighbor_idx = int(rng.choice(indices[i, 1:]))
        lam = rng.random()
        syn_samples.append(X_min[i] + lam * (X_min[neighbor_idx] - X_min[i]))

    X_res = np.vstack([X_arr, np.asarray(syn_samples)])
    y_res = np.concatenate([y_arr, np.ones(n_syn, dtype=int)])
    return X_res, y_res

def generate_dataset(n=15000, fraud_rate=0.015, seed=42):
    rng = np.random.default_rng(seed)
    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    def make_block(cnt, is_fraud):
        if not is_fraud:
            hour = rng.choice(np.arange(24), size=cnt, p=np.array([
                0.01,0.01,0.01,0.01,0.01,0.02,0.03,0.04,0.05,0.06,0.06,0.06,
                0.07,0.07,0.06,0.06,0.06,0.06,0.06,0.05,0.05,0.04,0.03,0.02
            ]))
            amount = np.clip(rng.lognormal(3.6, 0.95, cnt), 1.0, 2500.0)
            v1 = rng.normal(0.0, 1.0, cnt)
            v2 = rng.normal(0.0, 1.0, cnt)
            v3 = rng.normal(0.0, 1.0, cnt)
            v4 = rng.normal(0.0, 1.0, cnt)
            v5 = rng.normal(0.0, 1.0, cnt)
            cls = np.zeros(cnt, dtype=int)
        else:
            # Fraud tends to spike late night & carry shifted PCA-like features
            hour = rng.choice(np.arange(24), size=cnt, p=np.array([
                0.08,0.09,0.09,0.08,0.06,0.04,0.02,0.02,0.02,0.02,0.02,0.02,
                0.02,0.02,0.02,0.02,0.03,0.03,0.04,0.04,0.05,0.05,0.06,0.06
            ]))
            amount = np.clip(rng.lognormal(4.8, 1.15, cnt), 5.0, 5000.0)
            v1 = rng.normal(-2.1, 1.2, cnt)
            v2 = rng.normal(1.8, 1.1, cnt)
            v3 = rng.normal(-2.4, 1.3, cnt)
            v4 = rng.normal(2.2, 1.0, cnt)
            v5 = rng.normal(-0.8, 1.2, cnt)
            cls = np.ones(cnt, dtype=int)

        return pd.DataFrame({
            "Hour": hour,
            "Amount": np.round(amount, 2),
            "V1": np.round(v1, 4),
            "V2": np.round(v2, 4),
            "V3": np.round(v3, 4),
            "V4": np.round(v4, 4),
            "V5": np.round(v5, 4),
            "V6": np.round(rng.normal(0, 1, cnt), 4),
            "V7": np.round(rng.normal(0, 1, cnt), 4),
            "Class": cls,
        })

    df = pd.concat([make_block(n_legit, False), make_block(n_fraud, True)], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(CSV_PATH, index=False)
    return df

def main():
    df = generate_dataset()
    counts = df["Class"].value_counts()
    fraud_pct = counts[1] / len(df) * 100
    print("=== CLASS IMBALANCE ===")
    print(f"Total: {len(df):,} | Legitimate (0): {counts[0]:,} | Fraud (1): {counts[1]:,} ({fraud_pct:.2f}%)")

    # EDA: Amount distribution & Time-of-day fraud rate
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.kdeplot(data=df[df["Class"] == 0], x="Amount", label="Legitimate", fill=True, ax=axes[0], color="#4c72b0")
    sns.kdeplot(data=df[df["Class"] == 1], x="Amount", label="Fraud", fill=True, ax=axes[0], color="#c44e52")
    axes[0].set_xlim(0, 1000)
    axes[0].set_title("Transaction Amount Distribution (Fraud vs. Legitimate)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Amount ($)")
    axes[0].legend()

    hourly_fraud = df.groupby("Hour")["Class"].mean() * 100
    axes[1].plot(hourly_fraud.index, hourly_fraud.values, marker="o", linewidth=2.2, color="#c44e52")
    axes[1].set_title("Fraud Rate (%) by Hour of Day", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Hour of Day (0–23)")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].set_xticks(range(0, 24, 2))
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_fraud_eda.png"))
    plt.close()

    # Stratified split
    features = [c for c in df.columns if c != "Class"]
    X = df[features]
    y = df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    # Apply SMOTE on training set ONLY (prevents data leakage!)
    X_tr_smote, y_tr_smote = custom_smote(X_tr_s, y_train, target_ratio=0.25, k_neighbors=5, random_state=42)
    print(f"After SMOTE (train): total={len(y_tr_smote):,}, fraud={int(y_tr_smote.sum()):,}")

    models = {
        "Logistic Regression (SMOTE)": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest (SMOTE)": RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
    }

    results = []
    plt.figure(figsize=(12, 5))
    ax1 = plt.subplot(1, 2, 1)
    ax2 = plt.subplot(1, 2, 2)

    for name, model in models.items():
        model.fit(X_tr_smote, y_tr_smote)
        preds = model.predict(X_te_s)
        probs = model.predict_proba(X_te_s)[:, 1]
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        ap = average_precision_score(y_test, probs)
        results.append({
            "Model": name, "Precision": round(prec, 4), "Recall": round(rec, 4),
            "F1_Score": round(f1, 4), "ROC_AUC": round(auc, 4), "PR_AUC": round(ap, 4)
        })
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, target_names=["Legitimate", "Fraud"], digits=3))
        fpr, tpr, _ = roc_curve(y_test, probs)
        ax1.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")
        p_c, r_c, _ = precision_recall_curve(y_test, probs)
        ax2.plot(r_c, p_c, linewidth=2, label=f"{name} (AP={ap:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax1.set_title("ROC Curve", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend()

    ax2.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_roc_pr_curves.png"))
    plt.close()

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
    print("\n=== MODEL COMPARISON ===")
    print(res_df.to_string(index=False))

    # Feature importance from Random Forest
    rf = models["Random Forest (SMOTE)"]
    imp = pd.Series(rf.feature_importances_, index=features).sort_values()
    plt.figure(figsize=(8, 4.8))
    imp.plot(kind="barh", color="#c44e52")
    plt.title("Random Forest Feature Importance (Fraud Detection)", fontsize=12, fontweight="bold")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_feature_importance.png"))
    plt.close()
    print("ALL_CHARTS_SAVED")

if __name__ == "__main__":
    main()
