"""Made up applicants and stand-in models shared by the tests. None of the applicants are
rows from the dataset."""
import numpy as np
import pandas as pd

from src.config import ACTIONABLE, FEATURES, INTEGER_FEATURES
from src.recourse import permitted_range

CHANGEABLE = list(ACTIONABLE)
LOCKED = [feature for feature in FEATURES if feature not in ACTIONABLE]
RULES_MODEL = "gradient_boosting_monotone"

# Written like the applicants in src/examples.py (utilization as a percent).
NO_WAY_OUT = dict(revolving_utilization=85, monthly_income=2500, monthly_debt=900, open_credit_lines=3,
                  real_estate_loans=0, age=24, dependents=2, late_30_59=3, late_60_89=2, late_90=3)
NOTHING_TO_CHANGE = dict(revolving_utilization=0, monthly_income=0, monthly_debt=0, open_credit_lines=3,
                         real_estate_loans=0, age=25, dependents=0, late_30_59=2, late_60_89=1, late_90=1)
# Plain XGBoost approves this one once cards and debt are paid off, unless income rises as well.
RAISE_HURTS = dict(revolving_utilization=95, monthly_income=5000, monthly_debt=1500, open_credit_lines=4,
                   real_estate_loans=0, age=65, dependents=0, late_30_59=1, late_60_89=1, late_90=1)
# Under the model with rules the best case for this one lands under the cutoff but less than
# the safety margin under it. The applicant could be approved and still gets no suggestion.
ALMOST_UNDER_RULES = dict(revolving_utilization=110, monthly_income=3500, monthly_debt=1500, open_credit_lines=1,
                          real_estate_loans=3, age=24, dependents=1, late_30_59=3, late_60_89=0, late_90=1)
# The same under plain XGBoost: the lowest risk on its grid is under the cutoff and inside the margin.
ALMOST_UNDER_PLAIN = dict(revolving_utilization=102, monthly_income=9500, monthly_debt=1900, open_credit_lines=3,
                          real_estate_loans=3, age=64, dependents=2, late_30_59=3, late_60_89=0, late_90=2)
# None of these three values sits on a rounding step.
ODD_NUMBERS = dict(revolving_utilization=95.37, monthly_income=4217.3, monthly_debt=1903.37, open_credit_lines=4,
                   real_estate_loans=0, age=33, dependents=1, late_30_59=2, late_60_89=0, late_90=0)


def made_up_applicants(n: int, seed: int = 0) -> pd.DataFrame:
    """Random applicants drawn from plain ranges."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "revolving_utilization": rng.uniform(0, 1.2, n).round(2),
        "monthly_income": rng.choice([0, 1500, 2500, 3500, 4200, 5400, 7000, 9500, 15000], n),
        "monthly_debt": rng.choice([0, 300, 800, 1500, 1900, 3000, 6000], n),
        "open_credit_lines": rng.integers(0, 20, n),
        "real_estate_loans": rng.integers(0, 4, n),
        "age": rng.integers(21, 80, n),
        "dependents": rng.integers(0, 5, n),
        "late_30_59": rng.integers(0, 4, n),
        "late_60_89": rng.integers(0, 3, n),
        "late_90": rng.integers(0, 3, n),
    })
    return frame[FEATURES].astype({f: "int64" if f in INTEGER_FEATURES else "float64" for f in FEATURES})


def far_ends(applicants: pd.DataFrame) -> pd.DataFrame:
    """The far end of every permitted range, read from recourse.permitted_range. A feature
    with no room to move stays where it is."""
    far = applicants[CHANGEABLE].copy()
    for index, x in applicants.iterrows():
        for feature, (low, high) in permitted_range(x).items():
            far.loc[index, feature] = low if ACTIONABLE[feature] == "down" else high
    return far


class FixedRisk:
    """Stands in for a model. It gives everyone the same risk, so a test can put that risk
    exactly where it wants it."""

    def __init__(self, risk: float):
        self.risk = risk

    def predict_proba(self, X):
        risk = np.full(len(X), self.risk)
        return np.column_stack([1 - risk, risk])


class ApprovesOnly:
    """Stands in for a model. Risk is 0 for rows with exactly these values and 1 for anything else."""

    def __init__(self, **values):
        self.values = values

    def predict_proba(self, X):
        match = np.all([np.isclose(X[feature], value) for feature, value in self.values.items()], axis=0)
        risk = np.where(match, 0.0, 1.0)
        return np.column_stack([1 - risk, risk])


class ApprovesWhen:
    """Stands in for a model. `rule` takes the applicants and says yes or no for each one.
    Risk is `risk` where it says yes and 1 for the rest."""

    def __init__(self, rule, risk: float = 0.0):
        self.rule, self.risk = rule, risk

    def predict_proba(self, X):
        risk = np.where(self.rule(X), self.risk, 1.0)
        return np.column_stack([1 - risk, risk])


class CountsRows:
    """Wraps a real model and counts how many rows it is asked to score."""

    def __init__(self, model):
        self.model, self.steps, self.rows = model, model.steps, 0

    def predict_proba(self, X):
        self.rows += len(X)
        return self.model.predict_proba(X)
