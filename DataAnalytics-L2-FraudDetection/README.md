# Level 2 · Task 3 — Fraud Detection

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, scikit-learn (NearestNeighbors SMOTE, LogisticRegression, RandomForest), matplotlib, seaborn

## Objective
Detect fraudulent financial transactions in a heavily imbalanced dataset (1.5% fraud rate) using SMOTE oversampling, stratified splits, and precision/recall/ROC-AUC evaluation.

## Dataset
- credit_card_fraud.csv (15,000 transactions: 14,775 legitimate, 225 fraud = 1.50%)
- *Pure scikit-learn SMOTE (`NearestNeighbors`) included so no extra `imbalanced-learn` dependency is required.*

## Key Highlights & Results
- Explains why raw accuracy is misleading on imbalanced fraud datasets (a dummy 'all-legit' model scores 98.5% accuracy with 0% fraud detection).
- Custom **SMOTE** applied **strictly to the training set** (zero data leakage) raising fraud training examples from 169 to 2,770.
- **Random Forest (SMOTE):** Precision **90.16%**, Recall **98.21%**, F1 **0.9402**, ROC-AUC **0.9997**, PR-AUC **0.9813**.
- **Logistic Regression (SMOTE):** Precision **74.32%**, Recall **98.21%**, F1 **0.8462**, ROC-AUC **0.9998**, PR-AUC **0.9895**.
- Scalability note: for 1M tx/hour (~278 tx/s), deploy a lightweight quantized Logistic Regression or ONNX-exported tree model behind Kafka streaming with asynchronous analyst review queues.

## Repository Contents
- `Credit_Card_Fraud_Detection.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_fraud_eda.png`
- `outputs/02_roc_pr_curves.png`
- `outputs/03_feature_importance.png`

## How to Run
```bash
python run_analysis.py
```
Or open `Credit_Card_Fraud_Detection.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
