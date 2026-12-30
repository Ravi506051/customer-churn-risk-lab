# Customer Churn Risk Lab

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Prep-150458)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-F7931E)

A reproducible classification baseline for estimating subscription churn risk from tenure, charges, support activity, contract type and autopay status.

## Workflow

```text
Synthetic customer records
        |
        v
Train/test split with stratification
        |
        v
Scale numeric + one-hot encode categories
        |
        v
Logistic regression
        |
        v
ROC-AUC, average precision, confusion matrix
```

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The data is generated in code with a fixed seed. The holdout metrics only measure behavior on this synthetic fixture; they are not estimates of real customer churn performance.
