"""The best case for an applicant under the recourse rules and whether it clears the bar.

The model with monotonic rules can only lower risk or leave it the same when utilization
goes down, debt goes down or income goes up. The best case takes all three as far as they
can go. Every other option is a smaller version of those same moves, so it cannot be safer.
If the best case still misses the bar, nothing else will clear it.

The other models have no such rules. Plain XGBoost sometimes says risk goes up when
utilization drops or income rises, so its safest point can sit in the middle of the range
and not at the best case. A failing best case proves nothing there and every option has to
be checked.
"""
import numpy as np
import pandas as pd

from .config import ACTIONABLE, FEATURES, MAX_INCREASE, SAFETY_MARGIN


def best_case(applicants: pd.DataFrame, income_limit: float | None = None) -> pd.DataFrame:
    """Each applicant with every actionable feature moved as far as config allows: "down"
    features to zero and "up" features raised by MAX_INCREASE. With `income_limit` income
    also stops at that limit (as in shared.permitted_range) and never falls below where it starts.

    Returns a new frame with the same columns, types and index. Locked features are untouched.
    """
    best = applicants.copy()
    for feature, direction in ACTIONABLE.items():
        if direction == "down":
            best[feature] = 0.0
        else:
            raised = applicants[feature] * (1 + MAX_INCREASE)
            if feature == "monthly_income" and income_limit is not None:
                raised = np.maximum(applicants[feature], np.minimum(raised, income_limit))
            best[feature] = raised
    return best


def clears_bar(risk, threshold: float) -> np.ndarray:
    """True where a risk clears the bar a suggestion is held to: below threshold minus
    SAFETY_MARGIN. The best case check and the exhaustive search both ask this one function,
    so they cannot disagree about a risk that sits right on the bar.
    """
    # float() keeps the answer the same whether the cutoff arrives as a Python or a NumPy number
    return np.asarray(risk) < float(threshold) - SAFETY_MARGIN


def best_case_fails(model, threshold: float, applicants: pd.DataFrame, income_limit: float | None = None) -> np.ndarray:
    """One True or False per applicant. True means the best case still misses the bar a
    suggestion has to clear, which is risk below threshold minus SAFETY_MARGIN.

    For a model that obeys MONOTONE_RULES, True means no suggestion exists for that
    applicant. For any other model it proves nothing. `income_limit` is passed on to best_case.
    """
    risk = model.predict_proba(best_case(applicants, income_limit)[FEATURES])[:, 1]
    return ~clears_bar(risk, threshold)
