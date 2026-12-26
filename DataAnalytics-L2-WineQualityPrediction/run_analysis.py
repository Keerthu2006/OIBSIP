import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(BASE_DIR, "wine_quality_red.csv")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

def generate_dataset(n=1600, seed=42):
    rng = np.random.default_rng(seed)
    fixed_acidity = np.clip(rng.normal(8.3, 1.7, n), 4.6, 15.9)
    volatile_acidity = np.clip(rng.normal(0.53, 0.18, n), 0.12, 1.58)
    citric_acid = np.clip(rng.normal(0.27, 0.19, n), 0.0, 1.0)
    residual_sugar = np.clip(rng.lognormal(0.85, 0.45, n), 0.9, 15.5)
    chlorides = np.clip(rng.normal(0.087, 0.035, n), 0.012, 0.45)
    free_so2 = np.clip(rng.normal(15.8, 10.2, n), 1.0, 72.0)
    total_so2 = np.clip(free_so2 * rng.uniform(2.0, 4.0, n), 6.0, 289.0)
    density = np.clip(0.9967 + 0.0007 * (fixed_acidity - 8.3) - 0.0006 * (rng.normal(10.4, 1.1, n) - 10.4), 0.990, 1.004)
    pH = np.clip(3.31 - 0.05 * (fixed_acidity - 8.3) + rng.normal(0, 0.12, n), 2.74, 4.01)
    sulphates = np.clip(rng.normal(0.66, 0.17, n), 0.33, 2.0)
    alcohol = np.clip(rng.normal(10.4, 1.08, n), 8.4, 14.9)

    # Latent quality score driven by key physicochemical properties
    latent = (
        5.6
        + 0.42 * (alcohol - 10.4)
        - 1.85 * (volatile_acidity - 0.53)
        + 1.35 * (sulphates - 0.66)
        + 0.65 * (citric_acid - 0.27)
        - 0.005 * (total_so2 - 46.0)
        - 3.5 * (chlorides - 0.087)
        + rng.normal(0, 0.52, n)
    )
    quality = np.clip(np.round(latent).astype(int), 3, 8)

    df = pd.DataFrame({
        "fixed acidity": np.round(fixed_acidity, 2),
        "volatile acidity": np.round(volatile_acidity, 3),
        "citric acid": np.round(citric_acid, 2),
        "residual sugar": np.round(residual_sugar, 2),
        "chlorides": np.round(chlorides, 4),
        "free sulfur dioxide": np.round(free_so2, 1),
        "total sulfur dioxide": np.round(total_so2, 1),
        "density": np.round(density, 5),
        "pH": np.round(pH, 2),
        "sulphates": np.round(sulphates, 2),
        "alcohol": np.round(alcohol, 2),
        "quality": quality,
    })
    df.to_csv(CSV_PATH, index=False)
    return df

def bin_quality(q):
    if q <= 4:
        return "Low (3-4)"
    elif q <= 6:
        return "Medium (5-6)"
    return "High (7-8)"

def main():
    df = generate_dataset()
    print("=== DATASET INSPECTION ===")
    print("Shape:", df.shape)
    print("Nulls:", df.isnull().sum().sum())
    print("\nOriginal Quality Distribution:\n", df["quality"].value_counts().sort_index())

    # Quality distribution plots (original vs binned)
    df["quality_class"] = df["quality"].apply(bin_quality)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    q_counts = df["quality"].value_counts().sort_index()
    sns.barplot(x=q_counts.index, y=q_counts.values, ax=axes[0], hue=q_counts.index, palette="viridis", legend=False)
    axes[0].set_title("Original Quality Score Distribution (3–8)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Quality Score")
    axes[0].set_ylabel("Count")

    order = ["Low (3-4)", "Medium (5-6)", "High (7-8)"]
    c_counts = df["quality_class"].value_counts().reindex(order)
    sns.barplot(x=c_counts.index, y=c_counts.values, ax=axes[1], hue=c_counts.index, palette=["#c44e52", "#dd8452", "#55a868"], legend=False)
    axes[1].set_title("Binned 3-Class Quality Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Quality Class")
    for i, v in enumerate(c_counts.values):
        axes[1].text(i, v + 15, f"{v} ({v/len(df)*100:.1f}%)", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_quality_distribution.png"))
    plt.close()

    # Chemical feature distributions
    feature_cols = [c for c in df.columns if c not in ("quality", "quality_class")]
    fig, axes = plt.subplots(3, 4, figsize=(15, 9))
    axes = axes.flatten()
    for i, col in enumerate(feature_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color="#4c72b0", bins=25)
        axes[i].set_title(col, fontsize=10, fontweight="bold")
        axes[i].set_xlabel("")
    axes[-1].axis("off")
    plt.suptitle("Distribution of Physicochemical Wine Features", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_feature_distributions.png"))
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[feature_cols + ["quality"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Correlation Heatmap of Wine Features & Quality", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_correlation_heatmap.png"))
    plt.close()

    # Stratified split
    X = df[feature_cols]
    y = df["quality_class"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "SGD Classifier": make_pipeline(StandardScaler(), SGDClassifier(max_iter=1000, class_weight="balanced", random_state=42)),
        "SVC (RBF Kernel)": make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=42)),
    }

    results = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        macro_f1 = f1_score(y_test, preds, average="macro")
        results.append({"Model": name, "Accuracy": round(acc, 4), "Weighted_F1": round(f1, 4), "Macro_F1": round(macro_f1, 4)})
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, labels=order, digits=3, zero_division=0))
        cm = confusion_matrix(y_test, preds, labels=order)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=order, yticklabels=order, ax=ax, cbar=False)
        ax.set_title(f"{name}\nAcc={acc:.3f} | Macro F1={macro_f1:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_confusion_matrices.png"))
    plt.close()

    res_df = pd.DataFrame(results).sort_values("Weighted_F1", ascending=False)
    res_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
    print("\n=== MODEL COMPARISON ===")
    print(res_df.to_string(index=False))

    # Random Forest feature importance
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values()
    plt.figure(figsize=(8.5, 5.5))
    imp.plot(kind="barh", color="#4c72b0")
    plt.title("Random Forest Feature Importance (Wine Quality)", fontsize=12, fontweight="bold")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_rf_feature_importance.png"))
    plt.close()
    print("ALL_CHARTS_SAVED")

if __name__ == "__main__":
    main()
