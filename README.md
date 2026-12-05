# IMDB Movie Review Sentiment Analysis with TF-IDF and Classic ML

Classify IMDB movie reviews as positive or negative from the review text alone, using TF-IDF (20,000 features) with five classic models on a cleaned 20,000-review subsample.

## Results

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC | CV accuracy (3-fold) |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.8911** | 0.8913 | 0.8911 | 0.8911 | 0.9540 | **0.8748** |
| Linear SVC | 0.8866 | 0.8866 | 0.8866 | 0.8866 | 0.9509 | — |
| Logistic Regression C=10 | 0.8861 | 0.8861 | 0.8861 | 0.8861 | 0.9532 | — |
| SGD Log Loss | 0.8826 | 0.8834 | 0.8825 | 0.8825 | 0.9518 | — |
| MultinomialNB | 0.8670 | 0.8671 | 0.8671 | 0.8670 | 0.9336 | 0.8556 |

- Test set: **1,993 held-out reviews** (993 negative, 1,000 positive), 1,776 correct for the best model.
- Majority-class baseline: **0.5018** — the models are doing real work.
- Train–test gap: **0.0463** (train 0.9374 on a 5,000-row sample, test 0.8911) — quality-gate verdict: **fit looks balanced**.
- Final live demo in the notebook: **3/3 CORRECT** on the first three held-out test reviews.
- Honest ceiling: the often-quoted 90% figure does **not** hold on this cleaned subsample — 0.8911 is the measured ceiling for a bag-of-words model that ignores word order, negation and sarcasm. Full discussion in `REPORT.md`.

## Data

50,000 IMDB movie reviews (25,000 positive, 25,000 negative) in `IMDB_Dataset.csv`. The notebook samples 20,000 reviews (seed 42), lowercases and strips non-letters, and removes exact-duplicate reviews before the split, leaving **19,926 reviews** (9,997 positive, 9,929 negative). Split is 90/10, stratified, seed 42 (train 17,933 / test 1,993). **The data file is not shipped in the repository** — place `IMDB_Dataset.csv` in the same folder as the notebook to rerun it.

The words that push the best model most are `great` (+7.015), `best` (+5.720) and `excellent` (+5.422) towards positive, and `worst` (−8.345), `bad` (−7.724) and `waste` (−6.521) towards negative. Accuracy is highest on short reviews (0.9111 under 50 words) and lowest on long ones (0.8725 at 200–400 words).

The executed notebook stores no figure outputs (its plot cells render with `plt.show()` under the Agg backend, which attaches no image output), so there are no figures to show here — all results are tables.

## Files

- `41-imdb-sentiment-tfidf-90-github.ipynb` — the full analysis, 32 code cells, executed with stored outputs (0 errors). Loads the local `IMDB_Dataset.csv`, cleans and dedups, trains five TF-IDF models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — empty: the executed notebook stores no plot outputs.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn and scikit-learn. Place `IMDB_Dataset.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
