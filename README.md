# PAC — Predictive Analytics Competition

**Shawn Sun**  
APAN 5200 · Columbia University · December 2025

---

## Project Description

This repository contains materials for the **PAC (Predictive Analytics Competition)** project: a Kaggle-style regression task to predict **customer monthly spend** from demographic, financial, and behavioral features.

The goal is to build a model that generalizes well on held-out data, with performance evaluated by **RMSE** (Root Mean Squared Error). The workflow covers exploratory data analysis, preprocessing (including missing-value and categorical handling), multiple model families, hyperparameter tuning with **Optuna**, and a **stacking ensemble** that combines several base models with a Ridge meta-learner.

---

## Repository Contents

| File | Description |
|------|-------------|
| **Pre.ipynb** | Main report notebook: methodology, preprocessing pipeline, stacking design, Optuna tuning (two-stage LightGBM), and code for the full train/evaluate and submission workflow. |
| **Attempts.ipynb** | Exploratory work and early attempts: loading the data, basic EDA (e.g. `head`, missing values), and initial modeling tries. |
| **Stacking.pptx** | Slide deck summarizing the stacking approach, model choices, and key results. |

---

## Data and Task

- **Target:** `monthly_spend` (continuous).
- **Features:** Customer attributes such as age, gender, marital status, education, region, employment, income, credit metrics, card type, transaction counts and values, reward points, travel and utility usage, number of children, and number of credit cards (about 23 columns in the analysis dataset).
- **Evaluation:** RMSE on a hold-out set; optional log-transform of the target (e.g. `log1p`) for a dedicated LightGBM branch to handle right-skewed spend.

---

## Methodology Summary

1. **Preprocessing**
   - Simple imputation (median for numeric, mode for categorical) then **MICE (IterativeImputer)** on the 80% training split.
   - **One-hot encoding** for categoricals (no `drop_first`) to retain full information for tree-based models.
   - **80/20** train–test split; within the 80% training block, **K-fold** cross-validation to generate out-of-fold (OOF) predictions for stacking.

2. **Modeling**
   - Single models tried: linear regression, Ridge, Lasso, Elastic Net, GAM, Random Forest, XGBoost, LightGBM, CatBoost.
   - **Stacking ensemble:** base models include LightGBM, log-target LightGBM, XGBoost, Random Forest, and CatBoost; meta-learner is **RidgeCV** trained on OOF predictions.

3. **Hyperparameter Tuning**
   - **Optuna** used only for **LightGBM** (two-stage: wide search then narrow refinement) to balance performance and compute; other base models use sensible defaults.

4. **Final prediction**
   - Meta-learner combines base-model OOF predictions; for submission, base models can be retrained on full training data and the meta-learner on the full OOF matrix, then applied to the test set.

---

## How to Use

- Open **Pre.ipynb** for the main pipeline, tuning logic, and submission-oriented code (assumes data file such as `analysis_data.csv` in the same directory or path set accordingly).
- Open **Attempts.ipynb** for EDA and early experiments.
- Use **Stacking.pptx** for a high-level overview of the stacking strategy and results.

---

## Dependencies

Typical environment: Python 3.x with `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `optuna`, and `joblib`. GPU support for LightGBM is optional (`nvidia-smi` used for detection in the notebook).

---

## License

Course project; see course and university policies for use and attribution.
