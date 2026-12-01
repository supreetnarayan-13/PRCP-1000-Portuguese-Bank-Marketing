# Data Science Project: Portuguese Bank Term Deposit Prediction

**Project code:** PRCP-1000 | **Domain:** Finance / Banking | **Tools:** Python, pandas, scikit-learn, Jupyter

## Problem
A Portuguese bank ran phone marketing campaigns (May 2008 – November 2010) to sell term deposits. Only about 11% of customers subscribed. The goal is to:
1. Analyse the data (Task 1)
2. Build a model that predicts who will subscribe (Task 2)
3. Give the marketing team suggestions to increase subscriptions (Task 3)

## Dataset
- File: `bank-additional-full.csv` (about 41,000 calls, 20 input features)
- Customer details, last-contact details, campaign history, and economic indicators
- Target: `y` (subscribed: yes / no)

## Approach
1. **Data understanding:** checked duplicates and "unknown" values; `pdays = 999` means "never contacted before"
2. **EDA:** class imbalance, distributions, outliers, correlations, and subscription rate by job, month, contact type and previous outcome
3. **Preprocessing:** a "previously contacted" flag, capped extreme values, "unknown" kept as its own category, one-hot encoding and scaling inside a pipeline (no data leakage)
4. **Leakage control:** removed `duration` from the production model because call length is not known before the call
5. **Modelling:** stratified 80/20 split, 5-fold cross-validation, class weights for the imbalance
6. **Tuning:** randomized search on PR-AUC, and a decision threshold chosen from out-of-fold predictions
7. **Business evaluation:** gains and lift table

## Models compared
Dummy baseline, Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting (and XGBoost if installed).

## Results
| Metric (test set) | Value |
|---|---|
| Best model | Tuned HistGradientBoosting (threshold 0.671) |
| ROC-AUC | 0.813 |
| PR-AUC | 0.482 |
| Precision | 0.466 |
| Recall | 0.597 |
| F1 | 0.523 |

Calling the top 20% of customers by model score reaches about 67% of all buyers (top 30%: 75%). The top decile converts at 51.7%, about 4.6 times the average rate.
Most important features: nr.employed, cons.price.idx, contact, euribor3m, cons.conf.idx, emp.var.rate.

## Key findings
- Conversion is higher for customers who subscribed in a previous campaign, for cellular contacts, in low interest-rate periods, and for students and retired customers
- Conversion is lower in very busy months and after many repeated calls
- `duration` boosts scores but cannot be used in a real model, because it is only known after the call

## Recommendations for the marketing team
- Score customers before calling and contact the highest scores first
- Prioritise past successful customers and use cellular calls
- Limit repeated calls to the same person
- Spread campaigns across months and time them to the interest-rate cycle
- Run an A/B test and retrain the model regularly

## Files
- `PRCP-1000-PortugueseBank.ipynb`: full analysis, models, comparison report, challenges report and suggestions
- `bank_term_deposit_model.joblib`: saved production model

## How to run
```bash
pip install pandas numpy scikit-learn seaborn matplotlib joblib jupyter
jupyter notebook
```
Put `bank-additional-full.csv` in the same folder as the notebook, then run all cells.

## Limitations
The data is from 2008–2010 and economic conditions change, so the model needs regular retraining. A time-based split would be a useful further check.

## Author
Supreet Narayan V
