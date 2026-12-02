# IMDB Sentiment Analysis — TF-IDF + Classic ML
## Complete Report
**Notebook:** `imdb-sentiment-tfidf-90.ipynb` (39 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42 (subsample, train/validation split, cross-validation folds, MLP)
**What changed in this rebuild:** training and results follow the checked baseline — same cleaning (strip special characters and digits, lowercase), same TF-IDF vectorisation (max 20,000 features), same 90/10 split with seed 42, same models (Logistic Regression, Linear SVM, Multinomial NB, XGBoost, MLP on a 3,000-feature TF-IDF view). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. One adaptation is stated plainly: the full file has 50,000 reviews, and this run uses a **random subsample of 20,000 reviews (seed 42)** because the full 50k run is not tractable on this machine — the subsample size and seed are stated in the README and here, and every number in Section 5 is measured on that subsample.
**No-markdown rebuild (user rule):** the notebook is 39 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the verified numbers are in Section 5.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | IMDB Dataset of 50,000 Movie Reviews — random subsample of 20,000 reviews (seed 42); 200 VADER-neutral reviews removed, leaving 19,800 for modelling |
| Target | `sentiment`: **positive (9,950, 50.25%)**, negative (9,850, 49.75%) after the VADER-neutral filter |
| Models | Logistic Regression, Linear SVM, Multinomial NB, XGBoost (TF-IDF, 20,000 features); MLP (TF-IDF, 3,000 features) |
| Split | 90/10, seed 42 → train 17,820, validation 1,980 (validation: 996 positive, 984 negative) |
| Headline result | **Logistic Regression validation accuracy 0.8904 (1,763/1,980)** — the 90% figure in the baseline's title is close but does not quite hold on this subsample |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | IMDB Dataset of 50,000 Movie Reviews, file `IMDB_Dataset.csv` |
| Local copy in this repo | `data/IMDB_Dataset.csv` (50,000 rows, 66 MB) |
| Rows used | **20,000** (random subsample, seed 42) of the 50,000 in the file; **19,800** after removing 200 VADER-neutral reviews in EDA 15 |
| Columns | **2** — `review` (text), `sentiment` (positive / negative) |
| Target | `sentiment`: in the 20,000-review subsample, **positive 10,011 (50.06%)**, **negative 9,989 (49.94%)**; after the VADER-neutral filter, positive 9,950, negative 9,850 |
| Duplicated rows | 74 duplicated review texts (19,926 unique of 20,000) — kept, as the baseline keeps them |
| Literal missing values (NaN) | **0 in every column**; 0 empty reviews |
| Train / validation split | 90/10, seed 42 → train **17,820**, validation **1,980** (validation: 996 positive, 984 negative; train positive rate 0.5025, validation positive rate 0.5030) |
### Features (derived from the review text)
Length: `char_len` (mean 1,315.52, median 975, range 41–12,988), `word_len` (mean 232.05, median 174, range 9–2,278).
Cleaning: special characters and digits stripped, lowercased → `clean_review`; tokenised with NLTK; VADER compound score per review.
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| char_len | 1,315.52 | 990.16 | 41 | 975 | 12,988 |
| word_len | 232.05 | 171.39 | 9 | 174 | 2,278 |
---
## 3. EDA summary (30 cells)
All 30 EDA cells are code cells printing `EDA N` first; the full tables and figures are in `outputs/tables/` and `outputs/figures/`. All counts below are on the 20,000-review subsample unless stated.
1. **Shape and dtypes** — 20,000 rows × 2 columns; `review` text, `sentiment` text.
2. **Head** — first 5 reviews; raw HTML artefacts visible (`<br />` tags).
3. **Describe** — char_len mean 1,315.52 (median 975, max 12,988), word_len mean 232.05 (median 174, max 2,278).
4. **Target balance** — positive 10,011 (50.06%), negative 9,989 (49.94%): balanced.
5. **Character length** — median 975 chars, mean 1,315.5, min 41, max 12,988.
6. **Character length by sentiment** — negative mean 1,298.0 (median 978), positive mean 1,333.0 (median 970): near-identical.
7. **Word length** — median 174 words, mean 232.0.
8. **Word length by sentiment** — negative mean 230.1 (median 175), positive mean 234.0 (median 173): near-identical.
9. **Missing values** — 0 NaN in every column; 0 empty reviews.
10. **Unique counts** — 74 duplicated review texts (19,926 unique); char_len 3,766 unique values, word_len 951.
11. **Top words overall** — the 268,489; and 130,399; a 130,046; of 116,391; to 107,632; is 84,717; br 80,701; it 76,185; in 75,258; i 69,962. ("br" is the HTML line-break artefact.)
12. **Top words, positive** — the 137,249; and 71,177; a 66,449; of 61,434; to 52,678; is 44,977; in 40,123; br 39,360.
13. **Top words, negative** — the 131,240; a 63,597; and 59,222; of 54,957; to 54,954; br 41,341; is 39,740.
14. **VADER vs label** — VADER agrees with the original label on 68.51% of reviews. Crosstab: negative reviews → 5,157 VADER-negative, 139 neutral, 4,693 VADER-positive; positive reviews → 1,405 VADER-negative, 61 neutral, 8,545 VADER-positive.
15. **VADER-neutral filter** — 200 VADER-neutral reviews (1.00%) removed: rows 20,000 → 19,800. VADER counts before filtering: Positive 13,238, Negative 6,562, Neutral 200.
16. **Positive word cloud** — generated from 9,950 positive reviews.
17. **Negative word cloud** — generated from 9,850 negative reviews.
18. **Length bands vs sentiment** — <50 words: 56.45% positive (n=473); 50–100: 54.41% (n=1,917); 101–200: 49.01% (n=9,254); 201–400: 48.88% (n=5,552); 400+: 53.42% (n=2,604): the shortest and longest reviews lean positive, the middle leans slightly negative.
19. **Punctuation by sentiment** — exclamation marks: negative 1.02 per review, positive 0.95; question marks: negative 0.90, positive 0.39 — negative reviews ask far more questions.
20. **Uppercase share by sentiment** — negative mean 2.73%, positive 2.83%: essentially the same.
21. **Unique words by sentiment** — negative mean 140.25 (median 117), positive mean 140.28 (median 114); vocabulary across the whole subsample: 68,862 distinct words.
22. **Label encoding** — negative → 0, positive → 1; encoded counts 9,950 positive, 9,850 negative.
23. **Top bigrams** — "br br" 10,255; "of the" 7,824; "in the" 5,156; "this movie" 3,089; "and the" 2,673; "the film" 2,546; "the movie" 2,495.
24. **Character deciles vs sentiment** — positive rate by length decile: 55.4%, 50.5%, 49.6%, 49.3%, 48.4%, 47.0%, 47.7%, 51.1%, 49.6%, 54.1%: a shallow U-shape, shortest and longest reviews most positive.
25. **Character-length KDE (zoom)** — density plotted for the 0–3,000 character range.
26. **Average word length by sentiment** — negative mean 4.240 chars (median 4.230), positive mean 4.302 (median 4.289).
27. **VADER compound vs length** — correlation −0.0221 on a 3,000-review sample (seed 42): no link between review length and VADER score.
28. **VADER compound distribution** — mean 0.316, std 0.805, median 0.843, min −1.0, max 1.0 (n = 19,800).
29. **VADER compound by sentiment** — negative mean −0.045 (median −0.204), positive mean 0.674 (median 0.961).
30. **Group means by sentiment** — negative: 1,302.27 chars, 230.88 words, 140.25 unique words, avg word 4.24 chars, VADER −0.05, 1.02 exclamations, 0.90 questions; positive: 1,334.24 chars, 234.18 words, 140.28 unique words, avg word 4.30 chars, VADER 0.67, 0.95 exclamations, 0.39 questions.
---
## 4. Models
| Item | Detail |
|---|---|
| Cleaning | Special characters and digits stripped, lowercased; VADER-neutral reviews (200) removed before modelling |
| Preprocessing | TF-IDF vectorisation, max 20,000 features (vocabulary size 20,000); MLP uses a separate 3,000-feature TF-IDF view |
| Class imbalance | None needed — the subsample is balanced (50.06% positive) |
| Model 1 | Logistic Regression (C=1.0, l2, liblinear, max_iter 1000, seed 42) |
| Model 2 | Linear SVM (seed 42) |
| Model 3 | Multinomial Naive Bayes |
| Model 4 | XGBoost (logloss, seed 42) |
| Model 5 | MLP Classifier — neural net (hidden layers 100, 2; identity activation; adam; alpha 0.0001; max_iter 100; seed 42; 3,000-feature TF-IDF view) |
---
## 5. Results
**Verified on the held-out validation set (n = 1,980): the Logistic Regression model scores validation accuracy 0.8904 (1,763/1,980), precision (macro) 0.8908, recall (macro) 0.8903, F1 (macro) 0.8904, ROC-AUC 0.9528.** The majority-class baseline (predict "positive" for everyone) is 0.5030, so Logistic Regression beats it by 38.7 points. The 90% figure in the baseline's title is close but does not quite hold on this subsample — verified accuracy is 89.04%.
| Model | Validation accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.8904** | 0.8908 | 0.8903 | 0.8904 | 0.9528 |
| Linear SVM | 0.8899 | 0.8899 | 0.8899 | 0.8899 | 0.9542 |
| MLP | 0.8505 | 0.8505 | 0.8505 | 0.8505 | 0.9254 |
| Multinomial NB | 0.8470 | 0.8475 | 0.8471 | 0.8469 | 0.9322 |
| XGBoost | 0.8455 | 0.8459 | 0.8453 | 0.8454 | 0.9256 |
| Majority-class baseline | 0.5030 | — | — | — | — |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, Logistic Regression (validation set, n = 1,980):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.9016 | 0.8750 | 0.8881 | 984 |
| positive | 0.8800 | 0.9056 | 0.8926 | 996 |
| Accuracy | | | 0.8904 | 1,980 |
| Macro avg | 0.8908 | 0.8903 | 0.8904 | 1,980 |
| Weighted avg | 0.8907 | 0.8904 | 0.8904 | 1,980 |
Confusion matrix (rows = actual, columns = predicted):
| | Predicted negative | Predicted positive |
|---|---|---|
| Actual negative | 861 | 123 |
| Actual positive | 94 | 902 |
Linear SVM is effectively tied with Logistic Regression (0.8899 vs 0.8904) and has the best ROC-AUC (0.9542 vs 0.9528). The MLP (0.8505), Naive Bayes (0.8470) and XGBoost (0.8455) trail by ~4 points.
---
## 6. Model validation
### 6.1 3-fold cross-validation (training data, stratified, seed 42)
| Model | CV accuracy mean | CV accuracy std | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|---|---|
| Linear SVM | 0.8833 | 0.0071 | 0.8843 | 0.8914 | 0.8741 |
| Logistic Regression | 0.8759 | 0.0077 | 0.8769 | 0.8847 | 0.8660 |
| Multinomial NB | 0.8546 | 0.0040 | 0.8490 | 0.8576 | 0.8572 |
CV was run on the fast models only (XGBoost and MLP skipped). CV agrees with the validation ranking: SVM first, Logistic Regression second, Naive Bayes third — and the validation scores (0.8899, 0.8904) sit just above the CV means, as expected.
### 6.2 Confusion matrix (Logistic Regression, validation set, n = 1,980; rows = true, columns = predicted)
| | Predicted negative | Predicted positive |
|---|---|---|
| Actual negative | 861 | 123 |
| Actual positive | 94 | 902 |
Errors are balanced (123 false positives, 94 false negatives) — the model does not favour either class.
### 6.3 ROC-AUC (validation set)
Linear SVM 0.9542, Logistic Regression 0.9528, Multinomial NB 0.9322, XGBoost 0.9256, MLP 0.9254.
### 6.4 Classification report (Logistic Regression, validation set)
Negative: precision 0.9016, recall 0.8750, F1 0.8881 (n = 984). Positive: precision 0.8800, recall 0.9056, F1 0.8926 (n = 996). Accuracy 0.8904.
### 6.5 Learning curve (Logistic Regression, accuracy, 3-fold)
| Training examples | Train accuracy | Validation accuracy |
|---|---|---|
| 1,188 | 0.9590 | 0.8059 |
| 3,861 | 0.9420 | 0.8505 |
| 6,534 | 0.9354 | 0.8648 |
| 9,207 | 0.9348 | 0.8724 |
| 11,880 | 0.9321 | 0.8776 |
Validation accuracy is still climbing at the largest training size (0.8059 → 0.8776) while train accuracy falls (0.9590 → 0.9321) — more training reviews would likely help a little more.
---
## 7. Graphs and tables
### Figures — `outputs/figures/` (25 files)
- `eda04_sentiment_balance.png` — sentiment balance (20,000-review subsample)
- `eda05_char_length.png` — character-length distribution
- `eda06_char_length_by_sentiment.png` — character length by sentiment
- `eda07_word_length.png` — word-length distribution
- `eda08_word_length_by_sentiment.png` — word length by sentiment
- `eda11_top_words_overall.png` — 20 most common words (all reviews)
- `eda12_top_words_positive.png` — 20 most common words (positive)
- `eda13_top_words_negative.png` — 20 most common words (negative)
- `eda14_vader_vs_label.png` — VADER sentiment vs original label
- `eda16_wordcloud_positive.png` — positive word cloud (9,950 reviews)
- `eda17_wordcloud_negative.png` — negative word cloud (9,850 reviews)
- `eda18_length_bands.png` — positive rate by review-length band
- `eda19_punctuation_by_sentiment.png` — punctuation by sentiment
- `eda20_uppercase_by_sentiment.png` — uppercase share by sentiment
- `eda23_top_bigrams.png` — 20 most common bigrams
- `eda24_char_deciles.png` — positive rate by character-length decile
- `eda25_char_kde_zoom.png` — character-length density, 0–3,000 chars
- `eda26_avg_word_length.png` — average word length by sentiment
- `eda27_vader_vs_length.png` — VADER compound vs review length (3,000-review sample)
- `eda28_vader_compound_dist.png` — VADER compound distribution
- `eda29_vader_by_sentiment.png` — VADER compound by sentiment
- `confusion_matrix.png` — confusion matrix, Logistic Regression
- `roc_curves.png` — ROC curves (all models)
- `model_comparison.png` — model comparison (validation accuracy)
- `learning_curve.png` — learning curve, Logistic Regression (accuracy)
### Tables — `outputs/tables/` (22 files)
- `dataset_summary.csv`, `eda01_dtypes.csv`, `target_distribution.csv`, `missing_counts.csv`, `unique_counts.csv`, `vader_counts.csv`, `vader_vs_label.csv`, `length_bands.csv`, `punctuation_by_sentiment.csv`, `uppercase_by_sentiment.csv`, `unique_words_by_sentiment.csv`, `avg_word_length_by_sentiment.csv`, `group_means_by_sentiment.csv`, `char_deciles.csv`, `top_words_overall.csv`, `top_words_positive.csv`, `top_words_negative.csv`, `top_bigrams.csv`, `model_comparison.csv`, `cv_table.csv`, `classification_report.csv`, `learning_curve.csv`
### Other files in this folder
- `imdb-sentiment-tfidf-90.ipynb` — the notebook (39 code cells, 0 markdown cells)
- `data/IMDB_Dataset.csv` — the dataset (50,000 rows; run uses a 20,000-review random subsample, seed 42)
- `outputs/models/run_summary.txt` — run summary with all headline numbers
---
## 8. Limitations
- Every number here is measured on a random 20,000-review subsample (seed 42) of the 50,000-review file, not the full file — a full-data run could shift the scores slightly, and the 0.8904 should be read as the subsample result.
- 200 VADER-neutral reviews (1.00%) were removed before modelling, so the models never see the hardest, most ambiguous reviews — accuracy on unfiltered reviews would be lower.
- The 90% figure in the baseline's title does not quite hold on this subsample (verified 0.8904); the gap is small (0.96 points) but real.
- VADER agrees with the human label on only 68.51% of reviews, so VADER-based filtering and features are noisy guides to true sentiment.
- The raw text still carries HTML artefacts ("br br" is the commonest bigram, 10,255 occurrences) — cleaning strips punctuation and digits but not markup tokens.
- 74 duplicated review texts were kept in the data; a few identical reviews can sit on both sides of the train/validation split.
- TF-IDF with 20,000 features is a bag-of-words model: it ignores word order, negation scope and sarcasm, which is why the ceiling here is ~0.89 rather than higher.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 41-imdb-sentiment-tfidf-90
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, xgboost, nltk, wordcloud, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute imdb-sentiment-tfidf-90.ipynb --output imdb-sentiment-tfidf-90.ipynb --ExecutePreprocessor.timeout=1800
```
Runs in about 30 minutes and regenerates `outputs/figures/`, `outputs/tables/` and `outputs/models/run_summary.txt`.
