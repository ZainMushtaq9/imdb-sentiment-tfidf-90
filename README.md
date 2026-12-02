# IMDB Sentiment Analysis — TF-IDF + Classic ML

TF-IDF sentiment classification on movie reviews: Logistic Regression,
Linear SVM, Multinomial Naive Bayes, XGBoost and an MLP, compared on a
held-out validation set.

- **Dataset:** IMDB Dataset of 50,000 Movie Reviews — random subsample of **20,000 reviews, seed 42** (full 50k run not tractable here); 200 VADER-neutral reviews removed, leaving 19,800 for modelling
- **Notebook:** `imdb-sentiment-tfidf-90.ipynb` (39 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Verified results (validation n = 1,980)

| Model | Validation accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.8904** | 0.8908 | 0.8903 | 0.8904 | 0.9528 |
| Linear SVM | 0.8899 | 0.8899 | 0.8899 | 0.8899 | 0.9542 |
| MLP | 0.8505 | 0.8505 | 0.8505 | 0.8505 | 0.9254 |
| Multinomial NB | 0.8470 | 0.8475 | 0.8471 | 0.8469 | 0.9322 |
| XGBoost | 0.8455 | 0.8459 | 0.8453 | 0.8454 | 0.9256 |
| Majority-class baseline | 0.5030 | — | — | — | — |

Logistic Regression gets 1,763 of 1,980 validation reviews right (0.8904),
beating the majority baseline (0.5030) by 38.7 points. The 90% figure in
the baseline's title is close but does not quite hold on this subsample —
verified accuracy is 89.04%, just under 90%. Linear SVM is effectively tied
(0.8899) and has the best ROC-AUC (0.9542). 3-fold CV on the training set
agrees: SVM 0.8833 ± 0.0071, Logistic Regression 0.8759 ± 0.0077.

**What the data says:** the subsample is balanced (positive 10,011,
negative 9,989 of 20,000). Reviews average 232 words (median 174), up to
2,278 words. Positive and negative reviews look alike on the surface —
~140 unique words each, average word length 4.30 vs 4.24 chars — so the
signal is in the words, not the shape. VADER agrees with the human label on
only 68.51% of reviews, and 200 reviews (1.00%) are VADER-neutral. The
commonest bigram is "br br" (10,255) — an HTML line-break artefact left in
the raw text.

## Graphs

![Sentiment balance](outputs/figures/eda04_sentiment_balance.png)
![Character length by sentiment](outputs/figures/eda06_char_length_by_sentiment.png)
![Top words, positive](outputs/figures/eda12_top_words_positive.png)
![Top words, negative](outputs/figures/eda13_top_words_negative.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![ROC curves](outputs/figures/roc_curves.png)

## What's inside

- `imdb-sentiment-tfidf-90.ipynb` — clean notebook: 39 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), TF-IDF vectorisation (20,000 features), five-model comparison, 3-fold CV, learning curve
- `data/IMDB_Dataset.csv` — dataset (50,000 rows; the run uses a 20,000-review random subsample, seed 42)
- `outputs/figures/` — 25 PNG charts
- `outputs/tables/` — 22 CSV tables (model comparison, CV, classification report, dataset summary, …)

## How to run

```bash
cd 41-imdb-sentiment-tfidf-90
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
imdb-sentiment-tfidf-90.ipynb \
--output imdb-sentiment-tfidf-90.ipynb \
--ExecutePreprocessor.timeout=1800
```

Runs in about 30 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
