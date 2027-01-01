# Customer Churn Prediction — IBM Telco

**Author:** Abdulbasit Lukman

**Question:** Which telecom customers are likely to churn, how well can
that be predicted from account, service and billing attributes — and what
does the operating threshold cost in missed churners versus false alarms?

This project compares four classifiers under one leakage-safe preprocessing
pipeline on the IBM Telco Customer Churn dataset, selects the headline
model by cross-validation on the training set only, and reports held-out
test performance with the metrics that matter for an imbalanced retention
problem: ROC-AUC, PR-AUC (average precision) and recall, not accuracy
alone.

## Headline results (held-out test set)

Stratified 80/20 split (seed 42): train n=5,634, test n=1,409
(374 churners, 26.5% churn rate). Headline model: **logistic regression**,
selected for the best 5-fold out-of-fold PR-AUC on the training set
(0.658) — the tree models did not beat it.

| Metric (test set, threshold 0.5) | Logistic regression | Prevalence baseline |
|---|---|---|
| ROC-AUC | **0.842** (95% CI 0.818–0.863) | 0.500 |
| PR-AUC (average precision) | **0.633** (95% CI 0.577–0.686) | 0.265 |
| Accuracy | 0.806 | 0.735 |
| Precision | 0.657 | — |
| Recall (sensitivity) | 0.559 | 0.000 |
| Specificity | 0.895 | 1.000 |
| F1 | 0.604 | 0.000 |
| Brier score ↓ | 0.138 | 0.195 |

Confusion matrix at 0.5: TN 926 · FP 109 · FN 165 · TP 209. The model
flags 318 of 1,409 customers (22.6%) for retention attention and catches
209 of the 374 who actually churn.

**Reading this honestly:** ROC-AUC 0.84 is solid ranking, and PR-AUC 0.63
is well above the 0.27 prevalence floor — but at the default 0.5 threshold
the model still misses 44% of churners (165 of 374). Accuracy (0.806)
flatters it: predicting "nobody churns" already scores 0.735. Which
threshold is right depends on the cost of a retention offer versus the
value of a saved customer, so I also report a recall-targeted operating
point below rather than pretending 0.5 is principled.

![ROC curves](figures/roc_curve.svg)
![Precision–recall curves](figures/precision_recall_curve.svg)

### Model comparison (same pipeline, same protocol for all four)

| Model | CV ROC-AUC | CV PR-AUC | CV recall @0.5 | Test ROC-AUC | Test PR-AUC | Test recall @0.5 | Test precision @0.5 | Test F1 |
|---|---|---|---|---|---|---|---|---|
| **Logistic regression** | **0.846** | **0.658** | 0.543 | 0.842 | 0.633 | 0.559 | 0.657 | 0.604 |
| Logistic regression (class-weighted) | 0.845 | 0.657 | 0.801 | 0.841 | 0.633 | 0.783 | 0.504 | 0.614 |
| Random forest (500 trees) | 0.836 | 0.636 | 0.492 | 0.835 | 0.636 | 0.497 | 0.650 | 0.564 |
| Histogram gradient boosting | 0.831 | 0.636 | 0.508 | 0.829 | 0.630 | 0.527 | 0.612 | 0.566 |

CV = 5-fold out-of-fold predictions on the training set; selection used
CV PR-AUC because churners are the minority class and ranking them highly
is the operational goal. The class-weighted logistic regression ranks
customers almost identically (test ROC-AUC 0.841 vs 0.842) but its
probabilities are shifted up, so at 0.5 it flags 581 customers and
recalls 0.783 at precision 0.504 — a threshold effect, not a better
ranking. Its Brier score is worse (0.169 vs 0.138), so the unweighted
model's probabilities are the ones I would use for expected-value
calculations. Full numbers in [`results/metrics.json`](results/metrics.json).

![Model comparison](figures/model_comparison.svg)
![Confusion matrix](figures/confusion_matrix.svg)

### Threshold choice

A threshold of **0.267**, chosen from out-of-fold *training* predictions
as the highest threshold reaching at least 80% recall there (never tuned
on the test set), gives on the test set: recall **0.783** (293 of 374
churners caught), precision 0.514, specificity 0.732, F1 0.621, flagging
570 customers (40.5%). Compared with 0.5, that trades 168 extra false
alarms for 84 additional churners caught. Whether that trade is worth it
is a business decision about offer cost and customer lifetime value — the
model's job is to make the trade-off explicit and quantified.

### What drives the predictions

Permutation importance (drop in test PR-AUC when a feature is shuffled,
headline model):

| Feature | PR-AUC drop |
|---|---|
| tenure | 0.236 |
| InternetService | 0.075 |
| MonthlyCharges | 0.063 |
| Contract | 0.043 |
| TotalCharges | 0.025 |

Tenure dominates by a wide margin: customers who have stayed a long time
rarely leave, and most churn happens early. Contract type shows the same
pattern in the raw data — observed churn is 42.7% on month-to-month
contracts (n=3,875), 11.3% on one-year (n=1,473) and 2.8% on two-year
(n=1,695). These are associations in a snapshot, not causal effects:
moving a customer onto a longer contract does not by itself make them
loyal, and tenure is partly a *consequence* of not having churned.

![Permutation importance](figures/permutation_importance.svg)
![Churn by contract](figures/churn_by_contract.svg)

## Dataset

IBM Telco Customer Churn: 7,043 customers of a fictional telecom
provider, 21 columns. Each row is one customer with demographics
(gender, senior citizen, partner, dependents), account information
(tenure in months, contract, paperless billing, payment method, monthly
and total charges), subscribed services (phone, multiple lines, internet
type and six add-ons), and the target `Churn` — whether the customer left
within the last month. 1,869 customers churned (26.5%).

- Source used here: IBM's public GitHub repository,
  https://github.com/IBM/telco-customer-churn-on-icp4d — direct CSV:
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
  (no account needed; `train.py` downloads it automatically and records
  its SHA-256, `16320c9c…55e91`, in `results/metrics.json`).
- The same dataset is distributed by IBM Sample Data Sets and mirrored on
  Kaggle ("Telco Customer Churn"). Raw data are not redistributed in this
  repository (`data/` is gitignored).

**Data quirks handled explicitly:**

- `TotalCharges` arrives as text with **11 blank cells**, all for
  customers with tenure 0 (brand-new accounts that have not been billed
  yet). Blanks are coerced to missing and median-imputed inside the
  pipeline using training data only.
- `customerID` is an identifier, not a feature, and is dropped.
- Service add-ons use a third category ("No internet service" /
  "No phone service") rather than missing values; one-hot encoding keeps
  that distinction instead of collapsing it into "No".

## Method

1. **Cleaning:** `TotalCharges` → numeric (blanks → NaN); target
   `Churn` Yes/No → 1/0; `customerID` dropped.
2. **Split:** stratified 80/20 train/test, seed 42. Test set used only
   for final reporting.
3. **Preprocessing (inside the pipeline, fit on training folds only):**
   `ColumnTransformer` — numeric features (`SeniorCitizen`, `tenure`,
   `MonthlyCharges`, `TotalCharges`) get median imputation +
   standardisation; the 15 categorical features get most-frequent
   imputation + one-hot encoding (`handle_unknown="ignore"`). Scaling is
   required for logistic regression and harmless for the tree models, so
   every candidate sees identically transformed inputs and there is no
   leakage from test into imputation, encoding or scaling.
4. **Model comparison:** logistic regression, class-weighted logistic
   regression, random forest (500 trees), histogram gradient boosting —
   compared by 5-fold cross-validation within the training set
   (out-of-fold ROC-AUC/PR-AUC/recall), then evaluated once on the test
   set. Headline selected by CV PR-AUC.
5. **Threshold:** default 0.5 reported, plus a recall-targeted threshold
   chosen from out-of-fold training predictions (target ≥80% recall).
6. **Uncertainty:** bootstrap 95% CIs for test ROC-AUC and PR-AUC
   (2,000 resamples).
7. **Interpretation:** permutation importance on the test set
   (descriptive only, not used for selection) and observed churn rate by
   contract type.

## Limitations

- **Fictional, static snapshot.** The provider and customers are IBM
  sample data, not a real operator's records. There are no timestamps,
  no usage/call history, no support interactions, no competitor offers —
  the signals a production churn system would lean on most. Performance
  here does not transfer to any real customer base without retraining
  and validation on that base.
- **No temporal validation.** A random split measures interpolation
  within one snapshot. Real deployment predicts *future* churn from
  *past* data; that needs a time-based split, which this dataset cannot
  support.
- **Association, not causation.** Tenure and contract type predict churn
  partly because loyal customers accumulate tenure and choose longer
  contracts. The model can prioritise retention outreach; it cannot say
  which intervention will work, and targeting based on it needs an
  uplift/experiment design to prove value.
- **Threshold economics are illustrative.** The 80%-recall operating
  point is an example trade-off, not a recommendation — the right point
  depends on offer cost, save rate and customer value, none of which are
  in the data.
- **Fairness not assessed.** Gender and senior-citizen status are input
  features (as supplied in the dataset). Before any real use, error
  rates and offer allocation should be audited across demographic
  groups, and protected attributes considered for removal.
- **One split.** Mitigated by cross-validated model selection and
  bootstrap intervals, but test metrics still carry the uncertainty
  shown in the CIs above.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python train.py --smoke   # 1,500-row subset, verifies the pipeline
.venv/bin/python train.py           # full run; downloads data to data/
```

The full run takes under a minute on CPU and regenerates
`results/metrics.json` and all figures in `figures/`.

## Key takeaways

- On this dataset a regularised linear model ranks churners as well as
  gradient boosting (CV PR-AUC 0.658 vs 0.636): the signal is mostly
  additive — tenure, contract, internet service and charges — and the
  interpretable model is also the best-calibrated one (Brier 0.138).
- Accuracy is the wrong headline for churn: 0.735 is available by
  predicting nobody leaves. PR-AUC against the 0.265 prevalence floor
  and recall at a stated threshold describe the actual retention value.
- Class weighting does not improve ranking; it moves the operating
  point. Choosing that point explicitly from training predictions —
  with the false-alarm cost counted — is clearer than hiding it in the
  loss function.
- The strongest predictor, tenure, is also the least actionable. A
  useful churn programme pairs a ranking like this with interventions
  aimed at the early-tenure, month-to-month segment where churn
  concentrates, and measures save rate experimentally.

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Dataset: IBM Telco Customer Churn
sample data, downloaded from IBM's repository above and not redistributed
here.
