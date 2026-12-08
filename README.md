# Predictive Equipment Maintenance & Failure Classification

Machine Learning Foundations, End-Semester Practical Evaluation (Team 12)
Dev Bhoomi Uttarakhand University, Dehradun

## Goal
Predict whether a machine will fail and which failure type it is (TWF, HDF, PWF, OSF).

## Dataset
AI4I 2020 Predictive Maintenance, 10,000 synthetic records.
Source: https://archive.ics.uci.edu/dataset/601 (licence: CC BY 4.0)

## Methods
Feature engineering, SMOTE, Logistic Regression, SVM (RBF), AdaBoost, Gradient Boosting,
Optuna tuning, SHAP and partial dependence plots.

## Results (test set, tuned Gradient Boosting)
| Metric | Value |
|---|---|
| Macro F1 | 0.815 |
| Failure recall | 0.871 |
| Failure precision | 0.783 |
| PR-AUC (failure vs none) | 0.905 |

## Limitations
- Synthetic data, with no vibration or bearing signals.
- Tool wear failure is predicted poorly (F1 0.08).
- Rows with random or multiple failure types were removed.

## Run
    pip install -r requirements.txt
    jupyter notebook Team12_Predictive_Maintenance.ipynb
