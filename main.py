"""Train and evaluate a churn-risk baseline on reproducible synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "support_tickets"]
CATEGORICAL_FEATURES = ["contract", "autopay"]


def make_dataset(rows: int = 2400, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, rows)
    charges = rng.uniform(22, 125, rows)
    tickets = rng.poisson(1.4, rows)
    contract = rng.choice(
        ["monthly", "annual", "two_year"], rows, p=[0.57, 0.28, 0.15]
    )
    autopay = rng.choice(["yes", "no"], rows, p=[0.64, 0.36])
    log_odds = (
        -2.1
        + 0.032 * (charges - 65)
        + 0.032 * (24 - tenure)
        + 0.30 * tickets
        + 1.05 * (contract == "monthly")
        - 0.48 * (autopay == "yes")
    )
    probability = 1 / (1 + np.exp(-log_odds))
    churned = rng.binomial(1, probability)
    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": charges.round(2),
            "support_tickets": tickets,
            "contract": contract,
            "autopay": autopay,
            "churned": churned,
        }
    )


def main() -> None:
    data = make_dataset()
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    x_train, x_test, y_train, y_test = train_test_split(
        data[features],
        data["churned"],
        test_size=0.25,
        random_state=31,
        stratify=data["churned"],
    )

    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    model = make_pipeline(
        preprocessing, LogisticRegression(max_iter=1000, random_state=31)
    )
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    prediction = probability >= 0.5
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()

    print(f"Synthetic customers: {len(data):,}")
    print(f"Holdout customers: {len(y_test):,}")
    print(f"Churn prevalence: {data['churned'].mean():.1%}")
    print(f"Holdout ROC-AUC: {roc_auc_score(y_test, probability):.3f}")
    print(f"Holdout average precision: {average_precision_score(y_test, probability):.3f}")
    print("Confusion matrix at threshold 0.50 (TN, FP, FN, TP):")
    print(f"  {tn}, {fp}, {fn}, {tp}")
    print("All scores describe this synthetic fixture, not real customers.")


if __name__ == "__main__":
    main()
