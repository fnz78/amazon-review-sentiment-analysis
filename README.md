# Amazon Product Review Sentiment Analysis

Binary sentiment classification (positive / negative) of Amazon product reviews
using classic ML — TF-IDF features + Logistic Regression and Multinomial Naive Bayes.

## Dataset
- **Source:** Kaggle — Amazon Product Reviews (sentiment-labelled)
- **Size:** 30,846 reviews
- **Class balance:** 83.5% positive / 16.5% negative (imbalanced)
- **Input text:** `review_headline` + `review_body` combined
- **Label:** `sentiment` (0 = negative, 1 = positive)

## Pipeline
1. **Text cleaning** — lowercase, strip HTML tags (`<br />`), decode HTML entities,
   remove URLs / numbers / punctuation, collapse whitespace. Negation words
   (`not`, `never`, `don't`) are preserved because they flip sentiment.
2. **Feature extraction** — TF-IDF, `max_features=5000`, `ngram_range=(1,2)`,
   `min_df=2`, English stopwords.
3. **Train/test split** — 80/20, stratified on the label.
4. **Models compared**
   - Logistic Regression (baseline)
   - Logistic Regression with `class_weight='balanced'`
   - Multinomial Naive Bayes
5. **Evaluation** — accuracy, macro F1, weighted F1, per-class precision/recall/F1.

## Results

| Model | Accuracy | Macro F1 | Weighted F1 | Negative Recall |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.916 | 0.831 | 0.911 | 0.63 |
| Logistic Regression (balanced) | 0.886 | 0.823 | 0.894 | **0.88** |
| Multinomial Naive Bayes | 0.905 | 0.811 | 0.900 | 0.61 |

**Final model:** Logistic Regression with `class_weight='balanced'`.
Chosen over the higher-macro-F1 baseline because negative-class recall rose
from 0.63 → 0.88 — it catches far more unhappy reviews, which matters more
than a 0.008 macro-F1 difference for sentiment monitoring.

## Example predictions (held-out reviews)

| Review | Predicted | P(positive) |
|---|---|---|
| "This tablet is absolutely amazing, I love it!" | POSITIVE | 0.99 |
| "Worst product ever, it broke after one day. Don't buy." | NEGATIVE | 0.03 |
| "Not good. The battery dies fast and the screen freezes." | NEGATIVE | 0.12 |
| "Great value for the money, works perfectly." | POSITIVE | 0.94 |
| "I am very disappointed, the item arrived damaged and support was useless." | NEGATIVE | 0.02 |

## Stack
Python · Pandas · NumPy · Scikit-learn · Kaggle Notebook

## Files
- `amazon_sentiment_analysis.ipynb` — full notebook (cleaning, training, evaluation, inference)
- `README.md` — this file

## How to run
Open the notebook in Kaggle or Google Colab, attach the dataset, and run all cells top-to-bottom.
