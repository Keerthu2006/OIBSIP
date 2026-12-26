# Level 2 · Task 4 — Unveiling the Android App Market

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, numpy, matplotlib, seaborn, TextBlob, Plotly

## Objective
Analyze the Google Play Store ecosystem: clean messy string-typed metrics, evaluate category saturation, ratings, pricing/revenue, and perform review sentiment analysis with an interactive Plotly chart.

## Dataset
- googleplaystore.csv + googleplaystore_user_reviews.csv
- *Open `outputs/06_interactive_category_explorer.html` in any browser for interactive hover exploration.*

## Key Highlights & Results
- Cleaned string-formatted `Installs` (`10,000+`), `Price` (`$4.99`), `Size` (`18M` / `Varies with device`), missing ratings, and 25 duplicate app entries.
- Performed category saturation, ratings distribution, log-scale size vs. installs, pricing & estimated revenue analysis.
- Classified user reviews into Positive / Neutral / Negative using **TextBlob polarity** and mapped sentiment share across every category.
- Includes an **interactive Plotly HTML scatter chart** (`outputs/06_interactive_category_explorer.html`).

## Repository Contents
- `Google_Play_Store_Analysis.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_category_distribution.png`
- `outputs/02_ratings_analysis.png`
- `outputs/03_size_vs_installs.png`
- `outputs/04_pricing_revenue.png`
- `outputs/05_sentiment_by_category.png`

## How to Run
```bash
python run_analysis.py
```
Or open `Google_Play_Store_Analysis.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
