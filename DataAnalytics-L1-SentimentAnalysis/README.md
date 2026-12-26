# Level 1 · Task 4 — Sentiment Analysis

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, scikit-learn (TF-IDF, MultinomialNB, LogisticRegression, LinearSVC), matplotlib, seaborn

## Objective
Build and evaluate multi-class NLP sentiment classifiers (Positive, Neutral, Negative) using TF-IDF vectorization and compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM.

## Dataset
- customer_reviews_sentiment.csv (1,500 reviews: 46.7% Positive, 30.1% Negative, 23.1% Neutral)
- *Self-contained preprocessing requires no external NLTK corpus downloads.*

## Key Highlights & Results
- Full preprocessing pipeline: lowercasing, regex punctuation removal, stopword filtering, and stemming.
- TF-IDF with unigrams + bigrams (`ngram_range=(1, 2)`) converts text into weighted lexical features.
- **Model Comparison (test set, n=300):** Multinomial Naive Bayes **94.00%**, Logistic Regression **93.67%**, Linear SVM **93.67%**.
- **Error Analysis:** 18 misclassifications exported to `outputs/error_analysis_samples.csv` — predominantly mixed-sentiment contrast clauses (e.g., *'Great on paper, though it broke down sooner than expected'*), illustrating why bag-of-words struggles with discourse negation.

## Repository Contents
- `Sentiment_Analysis_NLP.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_sentiment_distribution.png`
- `outputs/02_top_keywords_by_sentiment.png`
- `outputs/03_confusion_matrices.png`

## How to Run
```bash
python run_analysis.py
```
Or open `Sentiment_Analysis_NLP.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
