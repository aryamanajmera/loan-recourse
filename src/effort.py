"""Effort score: how hard is a suggestion for a real person to carry out?

TODO (Aryaman): this is your part.

Distance treats every feature the same once it is scaled. People don't. Paying
a card down by 20 points of utilization and finding 20% more income can sit at
the same distance and feel nothing alike. The idea here is a score that weights
each change by how hard it is to make, so suggestions can be ranked by effort
and compared with the ranking by distance.

A simple first version:
  1. Give each actionable feature a difficulty weight (a dict is enough).
  2. Measure each change relative to where the applicant starts, for example
     (new - old) / old for income, so a raise of 500 costs a low earner more.
  3. Return the weighted sum. Lower = easier.

Once this returns a number, `python -m src.recourse` fills the `effort` column
in reports/recourse_suggestions.csv automatically and the app shows it.

Keep whatever you put here to your own simple design on public data. Check with
your research supervisor before anything from the lab's method goes in.
"""
import pandas as pd


# How hard is each feature to change for a real person? Bigger = harder.
WEIGHTS = {
    "revolving_utilization": 1,
    "monthly_debt": 2,
    "monthly_income": 3,
}


def effort_score(original: pd.Series, suggestion: pd.Series, meta: dict) -> float:
    total = 0.0
    for feature, weight in WEIGHTS.items():
        before, after = float(original[feature]), float(suggestion[feature])
        if before == after:
            continue
        # change as a share of where this person started
        change = abs(after - before) / max(before, 1e-9)
        total += weight * change
    return total