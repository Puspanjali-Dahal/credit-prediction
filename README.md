# Predicting business credit applicants for Universal Plus Bank

A predictive system identifying which customers are likely to apply for business credit, so the
bank can engage them before they go elsewhere.

[Technical report (PDF)](https://puspanjali-dahal.github.io/docs/credit-prediction-report.pdf) ·
[Client presentation (PDF)](https://puspanjali-dahal.github.io/docs/credit-prediction-presentation.pdf)

---

## The problem

Universal Plus wanted to move customer engagement from reactive to proactive. The obstacle is
that credit applications are rare: roughly 1 customer in 10 ever applies. That makes the useful
signal a minority class, and makes accuracy a misleading way to measure success.

## Data

100,000 anonymised customer records, 200 numerical features, one binary target.

Exploratory analysis found no outliers and broadly normal distributions, but three distinct
missingness problems:

| Group | Columns | Missing | Treatment |
|---|---|---|---|
| Small | 68 columns | 1 to 5 records each | Rows removed |
| Medium | `var_76`, `var_96` | ~5,000 each (5%) | Rows removed |
| High | `var_45` | ~40,000 (40%) | **Column dropped** |

Dropping `var_45` rather than imputing it was deliberate. At 40% missing, imputation would have
invented the majority of a distribution and distorted the feature. The total data loss from all
three treatments was under 5%.

Class balance was approximately 90:10.

## Method

CRISP-DM end to end. Train/test split 70/30, stratified so the class ratio holds in both. The
test set was left untouched until final evaluation.

**Balancing was applied to the training set only**, random undersampling combined with SMOTE.
Balancing the test set would have made the results meaningless as an estimate of live
performance.

Six classifiers compared, each tuned with `GridSearchCV`:

| Model | Role |
|---|---|
| Logistic Regression | Interpretable benchmark |
| Decision Tree | Interpretable baseline, `entropy`, max depth 9 |
| Random Forest | Ensemble baseline, 100 trees, max depth 10 |
| SVM (RBF) | Non-linear separation, C = 0.1, gamma = 0.01 |
| LightGBM | Leaf-wise boosting, class weight balanced |
| XGBoost | Sequential boosting, 700 estimators, lr 0.25 |

Information gain was computed per feature for interpretability, since a black box is a hard thing
to hand a credit team.

**The decision threshold was tuned to maximise F1** rather than left at the default 0.5. On an
imbalanced problem the default threshold is close to arbitrary.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **XGBoost** | **0.905** | **0.526** | 0.511 | **0.518** |
| LightGBM | 0.893 | 0.468 | **0.524** | 0.494 |
| SVM | 0.896 | 0.483 | 0.512 | 0.497 |
| Logistic Regression | 0.884 | 0.428 | 0.490 | 0.457 |
| Random Forest | 0.882 | 0.420 | 0.482 | 0.449 |
| Decision Tree | 0.716 | 0.171 | 0.480 | 0.252 |

ROC AUC: XGBoost 0.87, SVM 0.86, LightGBM 0.86, Logistic Regression 0.84, Random Forest 0.83,
Decision Tree 0.63.

**Read the accuracy column sceptically.** At 90:10 imbalance, a model that predicts "will not
apply" every single time scores 0.90. XGBoost's 0.905 is therefore close to meaningless on its
own, which is why the evaluation leans on precision-recall curves rather than ROC, and on
cumulative gain rather than either.

## The result that matters commercially

The F1 score of 0.518 is modest. The useful finding is elsewhere.

**Targeting the top 30% of customers by model score captures over 80% of future applicants.**

| Model | Positives captured in top 30% |
|---|---|
| **XGBoost** | **80.3%** |
| LightGBM | 79.9% |
| SVM | 79.7% |
| Logistic Regression | 76.5% |
| Random Forest | 75.4% |
| Decision Tree | 50.2% |

That converts a mediocre classifier into a workable outreach policy. The bank does not need to
know exactly who will apply. It needs a ranked list short enough to act on, and this delivers one.

XGBoost also kept false positives to 1,307, against 1,892 for Random Forest and 6,605 for the
Decision Tree. In an outreach context every false positive is wasted contact.

## Limitations

**Minority-class performance is genuinely constrained.** Precision of 0.53 means roughly half of
flagged customers will not apply. That is acceptable for outreach and would not be acceptable for
an automated decision.

**Many features carry little signal.** The variables are anonymised, so domain reasoning about
which ones should matter was not possible. Better performance likely needs better features rather
than a better algorithm.

**LightGBM achieved higher recall.** If the bank valued catching every potential applicant over
avoiding wasted contact, LightGBM would be the better choice. The XGBoost selection reflects a
balanced F1 objective, not a universal winner.

## Stack

`Python` · `scikit-learn` · `XGBoost` · `LightGBM` · `imbalanced-learn (SMOTE)` · `pandas` ·
`matplotlib`

---

*Group project of seven, MSc Business Analytics, Warwick Business School. I contributed to the
modelling and delivered the client-facing pitch presentation.*
