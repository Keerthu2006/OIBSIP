import os
import re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CORPUS_PATH = os.path.join(BASE_DIR, "corpus.txt")

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

RAW_SENTENCES = [
    "data analytics transforms raw information into actionable business insights for decision making",
    "machine learning models learn statistical patterns from historical training data to predict future outcomes",
    "exploratory data analysis helps analysts discover trends anomalies correlations and missing values quickly",
    "customer segmentation enables marketing teams to target specific groups with personalized offers",
    "python programming provides powerful libraries including pandas numpy scikit learn and matplotlib",
    "data cleaning removes duplicate records handles missing values and corrects inconsistent formatting",
    "sentiment analysis classifies customer reviews as positive negative or neutral using natural language processing",
    "linear regression predicts continuous numerical values such as house prices based on input features",
    "fraud detection identifies suspicious financial transactions in heavily imbalanced datasets using recall metrics",
    "predictive analytics supports healthcare retail finance education and logistics organizations worldwide",
    "data visualization communicates complex analytical findings clearly through charts graphs and dashboards",
    "feature engineering improves model accuracy by transforming raw variables into meaningful predictors",
    "cross validation evaluates machine learning performance reliably across multiple unseen data splits",
    "natural language processing powers autocomplete autocorrect search engines and conversational assistants",
    "statistical significance tests help researchers verify whether observed differences occur by chance",
    "database management systems organize structured records efficiently for fast querying and reporting",
    "cloud computing enables scalable data storage distributed processing and real time analytics pipelines",
    "business intelligence dashboards monitor key performance indicators revenue growth and customer retention",
    "random forest combines multiple decision trees to reduce overfitting and improve classification accuracy",
    "support vector machines separate distinct classes using optimal hyperplanes in high dimensional space",
    "clustering algorithms group similar observations together without requiring labeled target variables",
    "deep learning neural networks achieve strong performance on image recognition speech and text generation",
    "real time streaming analytics processes continuous event data to detect system errors immediately",
    "data governance ensures security privacy quality and regulatory compliance across enterprise datasets",
    "recommendation systems suggest relevant products movies and articles based on user behavior history",
    "time series forecasting estimates future demand sales revenue and inventory requirements accurately",
    "anomaly detection uncovers rare unexpected events in cybersecurity manufacturing and financial monitoring",
    "text preprocessing converts raw documents to lowercase tokens without punctuation or unnecessary noise",
    "bigram and trigram language models estimate word probabilities using previous context tokens",
    "edit distance measures the minimum number of insertions deletions and substitutions between words",
]

# Repeat with variations to create a larger realistic frequency corpus
def build_corpus():
    rng = np.random.default_rng(42)
    extra_phrases = [
        "data science and data analytics drive modern innovation across every industry",
        "good data quality leads to better machine learning predictions and higher accuracy",
        "customer behavior analysis improves retention revenue and customer satisfaction",
        "python data analysis tools make exploratory visualization simple and reproducible",
        "natural language models predict the next word accurately when given enough context",
    ]
    all_lines = []
    for _ in range(18):
        shuffled = list(RAW_SENTENCES)
        rng.shuffle(shuffled)
        all_lines.extend(shuffled)
    for _ in range(12):
        all_lines.extend(extra_phrases)
    corpus_text = "\n".join(all_lines)
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        f.write(corpus_text)
    return all_lines

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())

def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]

def char_ngram_jaccard(a, b, n=2):
    ga = {a[i:i+n] for i in range(max(1, len(a)-n+1))}
    gb = {b[i:i+n] for i in range(max(1, len(b)-n+1))}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)

def main():
    lines = build_corpus()
    all_tokens = []
    bigram_counts = defaultdict(Counter)
    trigram_counts = defaultdict(Counter)

    for line in lines:
        toks = tokenize(line)
        all_tokens.extend(toks)
        for i in range(len(toks) - 1):
            bigram_counts[toks[i]][toks[i + 1]] += 1
        for i in range(len(toks) - 2):
            trigram_counts[(toks[i], toks[i + 1])][toks[i + 2]] += 1

    vocab_freq = Counter(all_tokens)
    vocab = sorted(vocab_freq.keys())
    print(f"Total Tokens: {len(all_tokens):,} | Unique Vocabulary: {len(vocab):,}")

    # 1. Top 20 most frequent words bar chart
    top20 = vocab_freq.most_common(20)
    plt.figure(figsize=(10, 5.5))
    words = [w for w, _ in top20][::-1]
    freqs = [c for _, c in top20][::-1]
    plt.barh(words, freqs, color="#4c72b0")
    plt.title("Top 20 Most Frequent Words in Corpus", fontsize=13, fontweight="bold")
    plt.xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_top20_words.png"))
    plt.close()

    # 2. Autocomplete evaluation on 10 prefixes
    prefixes = [
        ("data", "analytics"),
        ("machine", "learning"),
        ("customer", "segmentation"),
        ("natural", "language"),
        ("linear", "regression"),
        ("fraud", "detection"),
        ("time", "series"),
        ("random", "forest"),
        ("data", "cleaning"),
        ("feature", "engineering"),
    ]
    ac_rows = []
    bi_hits = 0
    tri_hits = 0
    trigram_contexts = [
        (("exploratory", "data"), "analysis"),
        (("machine", "learning"), "models"),
        (("natural", "language"), "processing"),
        (("support", "vector"), "machines"),
        (("time", "series"), "forecasting"),
        (("real", "time"), "analytics"),
        (("business", "intelligence"), "dashboards"),
        (("deep", "learning"), "neural"),
        (("random", "forest"), "combines"),
        (("key", "performance"), "indicators"),
    ]

    for (w1, expected) in prefixes:
        top3 = [w for w, _ in bigram_counts[w1].most_common(3)]
        hit = expected in top3
        bi_hits += int(hit)
        ac_rows.append({"Model": "Bigram", "Prefix": w1, "Expected": expected, "Top_3_Predictions": ", ".join(top3), "Hit@3": hit})

    for (w1, w2), expected in trigram_contexts:
        top3 = [w for w, _ in trigram_counts[(w1, w2)].most_common(3)]
        hit = expected in top3
        tri_hits += int(hit)
        ac_rows.append({"Model": "Trigram", "Prefix": f"{w1} {w2}", "Expected": expected, "Top_3_Predictions": ", ".join(top3), "Hit@3": hit})

    ac_df = pd.DataFrame(ac_rows)
    ac_df.to_csv(os.path.join(OUT_DIR, "autocomplete_results.csv"), index=False)
    print("\n=== AUTOCOMPLETE (TOP-3 HIT RATE / RECALL@3) ===")
    print(f"Bigram Recall@3: {bi_hits/len(prefixes)*100:.1f}% | Trigram Recall@3: {tri_hits/len(trigram_contexts)*100:.1f}%")
    print(ac_df.head(10).to_string(index=False))

    # 3. Autocorrect evaluation on 20 misspelled words
    misspelled_pairs = [
        ("analytcs", "analytics"),
        ("machne", "machine"),
        ("lerning", "learning"),
        ("regresion", "regression"),
        ("classificaton", "classification"),
        ("custmer", "customer"),
        ("segmntation", "segmentation"),
        ("sentimnt", "sentiment"),
        ("predction", "prediction"),
        ("detction", "detection"),
        ("algoritm", "algorithm"),
        ("visulization", "visualization"),
        ("correlaton", "correlation"),
        ("procesing", "processing"),
        ("accurcy", "accuracy"),
        ("performnce", "performance"),
        ("databse", "database"),
        ("langauge", "language"),
        ("forecastng", "forecasting"),
        ("frad", "fraud"),
    ]

    def correct_levenshtein(word):
        candidates = [(levenshtein(word, v), -vocab_freq[v], v) for v in vocab if abs(len(v) - len(word)) <= 2]
        if not candidates:
            return word
        return min(candidates)[2]

    def correct_jaccard(word):
        best_v = max(vocab, key=lambda v: (char_ngram_jaccard(word, v, n=2), vocab_freq[v]))
        return best_v

    corr_rows = []
    lev_ok = 0
    jac_ok = 0
    for wrong, truth in misspelled_pairs:
        p_lev = correct_levenshtein(wrong)
        p_jac = correct_jaccard(wrong)
        l_hit = p_lev == truth
        j_hit = p_jac == truth
        lev_ok += int(l_hit)
        jac_ok += int(j_hit)
        corr_rows.append({
            "Misspelled": wrong, "Expected": truth,
            "Levenshtein_Pred": p_lev, "Lev_Correct": l_hit,
            "Jaccard_Pred": p_jac, "Jac_Correct": j_hit,
        })

    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(os.path.join(OUT_DIR, "autocorrect_results.csv"), index=False)
    lev_acc = lev_ok / len(misspelled_pairs)
    jac_acc = jac_ok / len(misspelled_pairs)
    print("\n=== AUTOCORRECT COMPARISON (20 MISSPELLED WORDS) ===")
    print(f"Levenshtein Accuracy: {lev_acc*100:.1f}% ({lev_ok}/20)")
    print(f"Char-Bigram Jaccard Accuracy: {jac_acc*100:.1f}% ({jac_ok}/20)")

    # Visualization: Algorithm Accuracy Comparison & Autocorrect Confusion Summary
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    algos = ["Bigram\nAutocomplete\n(Recall@3)", "Trigram\nAutocomplete\n(Recall@3)", "Levenshtein\nAutocorrect\n(Accuracy)", "Char-Bigram\nJaccard\n(Accuracy)"]
    scores = [bi_hits / len(prefixes) * 100, tri_hits / len(trigram_contexts) * 100, lev_acc * 100, jac_acc * 100]
    sns.barplot(x=algos, y=scores, hue=algos, palette=["#4c72b0", "#55a868", "#dd8452", "#8172b3"], legend=False, ax=axes[0])
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("Autocomplete & Autocorrect Algorithm Comparison", fontsize=11.5, fontweight="bold")
    for i, s in enumerate(scores):
        axes[0].text(i, s + 2, f"{s:.1f}%", ha="center", fontweight="bold")

    # Confusion-style matrix: Before vs After Autocorrect (Levenshtein)
    cm = np.array([[0, len(misspelled_pairs)], [lev_ok, len(misspelled_pairs) - lev_ok]])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Correct", "Incorrect"], yticklabels=["Before Correction", "After Levenshtein"], ax=axes[1], cbar=False)
    axes[1].set_title("Autocorrect Outcome Matrix (20 Misspelled Words)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_algorithm_comparison.png"))
    plt.close()
    print("ALL_CHARTS_SAVED")

if __name__ == "__main__":
    main()
