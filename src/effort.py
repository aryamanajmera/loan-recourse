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


def effort_score(original: pd.Series, suggestion: pd.Series, meta: dict) -> float:
    """Return the effort of moving from `original` to `suggestion`. Lower = easier.

    original, suggestion: one applicant's feature values before and after.
    meta: contents of models/meta.json (medians, MADs, feature ranges).
    """
    raise NotImplementedError
