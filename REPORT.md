# IMDB Movie Review Sentiment Analysis with TF-IDF and Classic Machine Learning

## 1. Title

IMDB Movie Review Sentiment Analysis with TF-IDF and Classic Machine Learning: a Cleaned 20,000-Review Subsample with an Honest 0.8911 Ceiling

## 2. Abstract

This project classifies IMDB movie reviews as positive or negative from the review text alone, using TF-IDF features (20,000 features, English stop words removed) with five classic models: Logistic Regression, Linear SVC, Logistic Regression with C=10, SGD (log loss) and Multinomial Naive Bayes. The file holds 50,000 reviews; the notebook works on a random subsample of 20,000 (seed 42), lowercases and strips non-letters, and removes exact-duplicate reviews before the split, leaving 19,926 reviews (9,997 positive, 9,929 negative). The split is 90/10, stratified, seed 42: 17,933 train, 1,993 test.

Logistic Regression is the best model at test accuracy **0.8911** (1,776/1,993 correct), precision 0.8913, recall 0.8911, F1 0.8911 and ROC-AUC 0.9540. Its 3-fold cross-validation accuracy on the training set is **0.8748** (std 0.0034). A majority-class dummy scores 0.5018, so the models are doing real work — but the headline is a ceiling, not a milestone: a bag-of-words model that ignores word order, negation scope and sarcasm tops out just under 0.89 here, and the often-quoted 90% figure does not hold on this cleaned subsample (0.8911, a gap of 0.89 points).

## 3. Gap

Two things were wrong with the numbers usually quoted for this task. First, the 90% figure does not survive a clean run: on a random 20,000-review subsample with exact-duplicate reviews removed before the split, the best of five TF-IDF models reaches 0.8911, not 0.90. Second, the earlier version of this notebook kept 74 exact-duplicate review texts in the data, so identical reviews could sit on both sides of the train/test split and quietly inflate the score; it also filtered out the hardest reviews (the VADER-neutral ones) before modelling, so the model never saw the most ambiguous cases.

What was missing was a run that states its ceiling honestly: duplicates removed before the split, no filtering of hard reviews, five models compared on the same split, and the result reported against cross-validation and a dummy baseline instead of against a round number in a title.

## 4. Innovation

The fix is a **cleaned, unfiltered, same-split comparison**:

- **Duplicates removed before the split.** After lowercasing and stripping non-letters, exact-duplicate reviews are dropped (20,000 sampled rows become 19,926). No identical review can appear on both sides of the split.
- **No hard-review filtering.** Every sampled review is modelled, including the ambiguous ones the earlier version dropped. The 0.8911 is measured on the full difficulty of the subsample.
- **Five models, one split.** MultinomialNB, Logistic Regression (C=1 and C=10), Linear SVC and SGD log-loss all run on the same 90/10 stratified split (seed 42) with the same 20,000-feature TF-IDF, so the ranking between them is a fair comparison, not five different experiments.
- **Interpretability, not just accuracy.** The notebook reports the words that push the best model towards positive (`great` +7.015, `best` +5.720, `excellent` +5.422) and towards negative (`worst` −8.345, `bad` −7.724, `waste` −6.521), plus accuracy by review-length band, so the ceiling can be explained: accuracy falls from 0.9111 on short reviews to 0.8725–0.8787 on long ones, where negation and mixed sentiment pile up.

## 5. Methodology

1. **Load** the local file `IMDB_Dataset.csv` (50,000 rows, columns `review` and `sentiment`).
2. **Explore** the raw file: shape, columns, dtypes, missing values (0), exact-duplicate rows (418 in the full file, 0.836%), target balance (25,000 positive / 25,000 negative).
3. **Clean**: random subsample of 20,000 reviews (seed 42); lowercase; strip everything that is not a lower-case letter or space; drop empty reviews; drop exact-duplicate reviews; map `sentiment` to a binary label (positive = 1). Result: 19,926 rows, 0 missing values, 0 duplicate reviews.
4. **Describe** the text: word count and character count by label (positive mean 241.03 words / 1,284.83 characters; negative 237.56 / 1,248.43), top words per class, positive share by review-length band.
5. **Split** 90/10, stratified, seed 42: train 17,933 (positive share 0.5017), test 1,993 (positive share 0.5018).
6. **Vectorise** with TF-IDF (max 20,000 features, English stop words removed) inside a pipeline per model, so the vocabulary is fit on training text only.
7. **Train** five models: MultinomialNB; Logistic Regression (max_iter=1000); Logistic Regression C=10; Linear SVC; SGDClassifier with log loss (max_iter=1000, tol=1e-3).
8. **Validate** with 3-fold stratified cross-validation on the training set for the two leading models, plus a majority-class dummy baseline.
9. **Evaluate** on the 1,993 held-out test reviews: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report, per-class results, errors by word-count band, vocabulary size (20,000). All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 50,000 IMDB movie reviews with a positive/negative label, in the file `IMDB_Dataset.csv`. **The data file is not shipped in the repository** — place `IMDB_Dataset.csv` in the same folder as the notebook to rerun it.

| Item | Value |
|---|---|
| File | `IMDB_Dataset.csv` (not shipped in the repository) |
| Rows as shipped | 50,000 (25,000 positive, 25,000 negative) |
| Columns | 2 — `review` (text), `sentiment` (positive / negative) |
| Missing values | 0 in every column; 0 empty reviews |
| Exact-duplicate rows (full file) | 418 (0.836%) |
| Subsample used | 20,000 reviews, random, seed 42 |
| Rows after cleaning | 19,926 (74 exact-duplicate reviews removed) |
| Labels after cleaning | Positive 9,997 (50.17%), negative 9,929 (49.83%) |
| Mean word count | Positive 241.03, negative 237.56 |
| Mean character count | Positive 1,284.83, negative 1,248.43 |
| Train / test split | 90/10, stratified, seed 42 → train 17,933, test 1,993 |
| TF-IDF vocabulary | 20,000 features, English stop words removed |

Positive reviews use `great`, `best`, `excellent` far more often; negative reviews use `worst`, `bad`, `waste`. The raw text still carries HTML artefacts — `br` is among the commonest tokens (39,341 occurrences in positive reviews, 41,117 in negative) — because cleaning strips punctuation and digits but not markup tokens. Reviews under 50 words are 55.7% positive; reviews over 400 words are 53.0% positive, so length alone barely separates the classes.

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 1,993)

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC | CV accuracy (3-fold, train only) |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.8911** | 0.8913 | 0.8911 | 0.8911 | 0.9540 | **0.8748** |
| Linear SVC | 0.8866 | 0.8866 | 0.8866 | 0.8866 | 0.9509 | — |
| Logistic Regression C=10 | 0.8861 | 0.8861 | 0.8861 | 0.8861 | 0.9532 | — |
| SGD Log Loss | 0.8826 | 0.8834 | 0.8825 | 0.8825 | 0.9518 | — |
| MultinomialNB | 0.8670 | 0.8671 | 0.8671 | 0.8670 | 0.9336 | 0.8556 |

Best model by test accuracy: **Logistic Regression**. The majority-class dummy baseline scores **0.5018** on the test set. Correct predictions: 1,776 of 1,993.

### Cross-validation folds (3-fold, training set)

| Model | CV accuracy per fold | CV mean | CV std |
|---|---|---|---|
| Logistic Regression | 0.8796, 0.8727, 0.8720 | 0.8748 | 0.0034 |
| MultinomialNB | 0.8662, 0.8503, 0.8503 | 0.8556 | 0.0075 |

### Classification report — Logistic Regression, test set (n = 1,993)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (negative) | 0.8984 | 0.8812 | 0.8897 | 993 |
| 1 (positive) | 0.8842 | 0.9010 | 0.8925 | 1,000 |
| **Accuracy** | | | **0.8911** | **1,993** |
| Macro avg | 0.8913 | 0.8911 | 0.8911 | 1,993 |
| Weighted avg | 0.8913 | 0.8911 | 0.8911 | 1,993 |

Confusion matrix (rows true, columns predicted): [[875, 118], [99, 901]] — 118 negative reviews called positive, 99 positive reviews called negative. The errors are nearly symmetric; neither class is systematically favoured.

### What the model learned (Logistic Regression coefficients)

| Words pushing towards positive | Coefficient | Words pushing towards negative | Coefficient |
|---|---|---|---|
| great | 7.015 | worst | −8.345 |
| best | 5.720 | bad | −7.724 |
| excellent | 5.422 | waste | −6.521 |
| perfect | 3.977 | awful | −6.174 |
| loved | 3.918 | boring | −5.489 |
| amazing | 3.839 | terrible | −5.127 |
| wonderful | 3.701 | poor | −4.831 |
| love | 3.594 | stupid | −4.181 |

### Errors by review length

| Word-count band | Accuracy |
|---|---|
| Under 50 | 0.9111 |
| 50–100 | 0.9111 |
| 100–200 | 0.9015 |
| 200–400 | 0.8725 |
| Over 400 | 0.8787 |

Accuracy is highest on short reviews and lowest on long ones, where a review can praise one thing and damn another. The executed notebook stores no figure outputs (its four plot cells render with `plt.show()` under the Agg backend, which attaches no image output), so this report carries tables only and `figures/` is empty.

## 8. Validation

- **Cross-validation:** 3-fold stratified CV on the 17,933 training reviews only. Logistic Regression scores 0.8796, 0.8727, 0.8720 (mean 0.8748, std 0.0034); MultinomialNB scores 0.8662, 0.8503, 0.8503 (mean 0.8556, std 0.0075). Test accuracy (0.8911) sits 0.0163 above the CV mean — slightly optimistic relative to CV, but within a plausible split-to-split range on n = 1,993.
- **Train/test gap:** Logistic Regression train accuracy on a 5,000-row training sample is 0.9374, test accuracy 0.8911, gap 0.0463. Quality-gate verdict printed by the notebook: **fit looks balanced** (gap under 0.10).
- **Overfit / underfit verdict:** neither. The train–test gap is small, CV and test agree within 0.02, and all five models land in a narrow 0.867–0.891 band — the signature of a data ceiling, not a fitting problem. The ceiling is the bag-of-words representation: TF-IDF ignores word order, negation scope and sarcasm, so no linear model on these features goes much past 0.89.
- **Honest reading of 0.8911:** the score is real on this cleaned subsample and its limits are the subsample's limits. It is measured on 20,000 of the 50,000 reviews, so a full-data run could shift it slightly; the raw text still carries HTML artefacts (`br` tokens); and the headline 90% figure does not hold here — the gap is small (0.89 points) but real.
- **Data quality:** 0 missing values; 418 exact-duplicate rows in the full file, 74 of them inside the subsample, all removed before the split; 0 duplicate reviews remain after cleaning.

## 9. Final prediction demo

The last notebook cell runs the best model (Logistic Regression, test accuracy 0.8911) live on the first 3 held-out test reviews, taken in order, with the true label next to each prediction:

| Sample | Predicted | True | Verdict |
|---|---|---|---|
| 0 | 0 (negative) | 0 (negative) | CORRECT |
| 1 | 0 (negative) | 0 (negative) | CORRECT |
| 2 | 0 (negative) | 0 (negative) | CORRECT |

**Correct: 3 / 3.**

## 10. Future plan

1. **Full-data run:** repeat the same pipeline on all 50,000 reviews to check whether the 0.8911 ceiling moves.
2. **Strip HTML artefacts:** remove markup tokens such as `br` before vectorising and re-measure.
3. **Word order:** compare TF-IDF against word n-grams (bigrams/trigrams) and a small transformer or LSTM, keeping the same split so the comparison is fair.
4. **Negation handling:** add negation-scope features (e.g. `not_good`) and check the long-review error band.
5. **Threshold and calibration:** the two classes are balanced, but a calibrated probability would make the model usable as a scorer rather than a hard classifier.
6. **Error audit:** manually read a sample of the 217 test errors to separate sarcasm, mixed sentiment and genuinely ambiguous reviews.

## 11. References

- IMDB Dataset of 50,000 Movie Reviews — 25,000 positive / 25,000 negative labelled reviews, file `IMDB_Dataset.csv`. (Data provenance; the file is not shipped in this repository.)
- Scikit-learn — TfidfVectorizer, LogisticRegression, LinearSVC, SGDClassifier, MultinomialNB, StratifiedKFold cross-validation, classification metrics.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `41-imdb-sentiment-tfidf-90-github.ipynb` — 32 code cells, all executed with stored outputs (execution counts 1–32, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data file.
- **File needed in the same folder:** `IMDB_Dataset.csv` (50,000 rows, columns `review` and `sentiment`). The notebook loads this local file only — no download step and no external data path. The file is not shipped in the repository.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, Seaborn, scikit-learn. Random seeds are fixed (`random_state=42`) for the subsample, the split, the cross-validation folds and the models, so a rerun gives the same numbers.
- **Split rule (exact):** random subsample of 20,000 reviews (seed 42), lowercase + strip non-letters, drop exact-duplicate reviews → 19,926 rows; 90/10 stratified split (seed 42) → train 17,933, test 1,993.
- **Expected outputs:** Logistic Regression test accuracy 0.8911 with CV 0.8748; Linear SVC 0.8866; MultinomialNB 0.8670 with CV 0.8556; dummy baseline 0.5018; quality-gate verdict `fit looks balanced`; final demo 3/3 CORRECT.
- **Figures:** the executed notebook stores no figure outputs, so `figures/` is empty; all results in this report are tables from the stored cell outputs.
