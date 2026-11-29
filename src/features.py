"""Feature engineering.

This runs INSIDE each model pipeline, not before it. That matters for recourse:
a suggestion changes raw inputs like monthly_income, and the derived columns
(debt to income, income per person) are then recomputed automatically.
"""
import numpy as np
import pandas as pd

from .config import LATE_FEATURES


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    income = X["monthly_income"]
    X["debt_to_income"] = (X["monthly_debt"] / income.clip(lower=1)).clip(upper=10)
    X["income_per_person"] = income / (1 + X["dependents"])
    X["total_late"] = X[LATE_FEATURES].sum(axis=1)
    X["ever_late"] = (X["total_late"] > 0).astype(int)
    # money columns are heavily right skewed, so the linear model and the
    # neural network see them on a log scale
    for col in ["monthly_income", "monthly_debt", "income_per_person"]:
        X[col] = np.log1p(X[col])
    return X
