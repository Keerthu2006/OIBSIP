# Level 2 · Task 2 — Wine Quality Prediction

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, scikit-learn (RandomForest, SGDClassifier, SVC), matplotlib, seaborn

## Objective
Predict wine quality categories from physicochemical properties by comparing Random Forest, SGD Classifier, and RBF-kernel SVC with stratified evaluation.

## Dataset
- wine_quality_red.csv (1,600 samples, 11 physicochemical features)
- *Schema matches the UCI Red Wine Quality dataset.*

## Key Highlights & Results
- Quality scores (3–8) binned into **3 balanced-intent classes:** `Low (3-4)`, `Medium (5-6)`, `High (7-8)` to address severe tail sparsity (scores 3 and 8 had only 8 and 16 rows).
- **Random Forest:** Accuracy **80.94%**, Weighted F1 **0.7685**, Macro F1 **0.5175**.
- **SVC (RBF Kernel):** Accuracy **70.00%**, Weighted F1 **0.7274**, Macro F1 **0.6089** (best minority-class recall!).
- **SGD Classifier:** Accuracy **68.44%**, Weighted F1 **0.7136**, Macro F1 **0.5720**.
- Deployment insight: choose **Random Forest** if overall accuracy matters most, or **SVC** if catching Low/High outlier wines is prioritized.

## Repository Contents
- `Wine_Quality_Prediction.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_quality_distribution.png`
- `outputs/02_feature_distributions.png`
- `outputs/03_correlation_heatmap.png`
- `outputs/04_confusion_matrices.png`
- `outputs/05_rf_feature_importance.png`

## How to Run
```bash
python run_analysis.py
```
Or open `Wine_Quality_Prediction.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
