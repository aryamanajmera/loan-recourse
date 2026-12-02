"""Effort score: how hard is a suggestion for a real person to carry out?

Distance treats every feature the same once it is scaled. People don't. Paying
a card down by 20 points of utilization and finding 20% more income can sit at
the same distance and feel nothing alike.

This score weights each change by how hard that kind of change is to make and
measures it relative to where the applicant starts. Lower = easier.
"""
import pandas as pd


# How hard is each feature to change for a real person? Bigger = harder.
#   1  card utilization: one action the person controls once they have the cash
#   2  debt payments: means paying off or refinancing a loan, more money and time
#   3  income: depends on an employer or a new job, slowest and least in their control
WEIGHTS = {
    "revolving_utilization": 1,
    "monthly_debt": 2,
    "monthly_income": 3,
}


def effort_score(original: pd.Series, suggestion: pd.Series, meta: dict, weights: dict = WEIGHTS) -> float:
    """Pass `weights` to try a different weighting. src/effort_sensitivity.py does this."""
    total = 0.0
    for feature, weight in weights.items():
        before, after = float(original[feature]), float(suggestion[feature])
        if before == after:
            continue
        # change as a share of where this person started
        change = abs(after - before) / max(before, 1e-9)
        total += weight * change
    return total
