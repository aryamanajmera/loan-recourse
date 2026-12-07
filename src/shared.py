"""What both recourse searches and the app share: loading the saved models, the predicted
risk, where a suggestion may move, how a suggested value is rounded and the scores a
suggestion is judged by.

Nothing here imports DiCE, so the grid search in search.py runs without it.
"""
import json

import joblib
import numpy as np
import pandas as pd

from .config import ACTIONABLE, FEATURES, MAX_INCREASE, MODELS_DIR, ROUND_TO
from .effort import effort_score

ACTIONABLE_FEATURES = list(ACTIONABLE)


def load_model(name: str):
    return joblib.load(MODELS_DIR / f"{name}.joblib")


def load_meta() -> dict:
    return json.loads((MODELS_DIR / "meta.json").read_text())


def p_default(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X[FEATURES])[:, 1]


def permitted_range(x: pd.Series, income_limit: float | None = None) -> dict:
    """Where each actionable feature may move for this applicant. Features with no room are left out.

    `income_limit` caps how high income may go, on top of the 50% rule. The app and the report
    scripts leave it out. The API passes the highest income it accepts, so every suggestion it
    returns is an applicant it would accept."""
    ranges = {}
    for feature, direction in ACTIONABLE.items():
        value = float(x[feature])
        low, high = (0.0, value) if direction == "down" else (value, value * (1 + MAX_INCREASE))
        if feature == "monthly_income" and income_limit is not None:
            high = max(value, min(high, income_limit))
        if high > low:
            ranges[feature] = [low, high]
    return ranges


def score(model, threshold: float, meta: dict, x: pd.Series, cfs: pd.DataFrame) -> pd.DataFrame:
    """Add validity, sparsity, distance and effort columns to counterfactuals for applicant x."""
    out = cfs.copy()
    delta = (cfs[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs()
    out["p_default"] = p_default(model, cfs) if len(cfs) else []
    out["valid"] = out["p_default"] < threshold                 # does the decision flip?
    out["features_changed"] = (delta > 1e-9).sum(axis=1)        # sparsity
    out["distance"] = (delta / pd.Series(meta["mad"])).sum(axis=1)  # proximity, in MADs. Lower = closer
    try:
        out["effort"] = [effort_score(x, row, meta) for _, row in cfs.iterrows()]
    except NotImplementedError:
        out["effort"] = np.nan
    return out


def round_outward(x: pd.Series, cfs: pd.DataFrame, income_limit: float | None = None) -> pd.DataFrame:
    """Round suggested values to friendly steps, always away from the applicant's
    current value so rounding can't undo the flip. Stays inside the permitted range."""
    out = cfs.copy()
    ranges = permitted_range(x, income_limit)
    for feature, direction in ACTIONABLE.items():
        step = ROUND_TO[feature]
        changed = (out[feature] - x[feature]).abs() > 1e-9
        scaled = out.loc[changed, feature] / step
        rounded = ((np.floor(scaled) if direction == "down" else np.ceil(scaled)) * step).round(6)
        if feature in ranges:
            rounded = rounded.clip(*ranges[feature])
        out.loc[changed, feature] = rounded
    return out
