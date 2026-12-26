# Level 2 · Task 5 — Autocomplete and Autocorrect Data Analytics

**Intern:** Keerthana S  
**Track:** Data Analytics | **Oasis Infobyte SIP (`OIB/D2/IP1751`)**  
**Tech Stack:** Python, pandas, collections, matplotlib, seaborn

## Objective
Implement and benchmark n-gram autocomplete models (Bigram vs. Trigram) and edit-distance autocorrect algorithms (Levenshtein vs. Char-Bigram Jaccard) on a preprocessed text corpus.

## Dataset
- corpus.txt (generated multi-domain data analytics & ML English corpus)
- *Self-contained implementations require zero external downloads or `pyspellchecker` installation.*

## Key Highlights & Results
- Tokenization, lowercasing, punctuation stripping, and frequency vocabulary construction.
- Tested **Bigram & Trigram autocomplete** on 10 multi-word prefixes (reporting Top-3 predictions and Recall@3).
- Implemented **custom Levenshtein edit-distance** and **character-bigram Jaccard similarity** autocorrectors; evaluated across 20 deliberately misspelled words.
- Includes discussion of limitations compared to production transformer keyboards (Gboard/SwiftKey) such as contextual embeddings, personalization, and keyboard-layout proximity weights.

## Repository Contents
- `Autocomplete_Autocorrect_Analytics.ipynb` — Complete Jupyter Notebook with narrative, code, and outputs
- `run_analysis.py` — Standalone reproducible Python script
- `outputs/01_top20_words.png`
- `outputs/02_algorithm_comparison.png`

## How to Run
```bash
python run_analysis.py
```
Or open `Autocomplete_Autocorrect_Analytics.ipynb` in Jupyter Notebook / VS Code and click **Run All**.
