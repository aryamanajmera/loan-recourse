"""Made up applicants used by the app and the tests. None of these are rows from the dataset.

Card utilization is written as a percent here, the way the app's slider shows it.
"""
import pandas as pd

from .config import FEATURES, INTEGER_FEATURES

EXAMPLES = {
    "Maxed out cards": dict(revolving_utilization=95, monthly_income=4200, monthly_debt=1900, open_credit_lines=4,
                            real_estate_loans=0, age=33, dependents=1, late_30_59=2, late_60_89=0, late_90=0),
    "Solid record": dict(revolving_utilization=8, monthly_income=9500, monthly_debt=1800, open_credit_lines=9,
                         real_estate_loans=1, age=48, dependents=1, late_30_59=0, late_60_89=0, late_90=0),
    "History of late payments": dict(revolving_utilization=60, monthly_income=5200, monthly_debt=1500, open_credit_lines=7,
                                     real_estate_loans=1, age=41, dependents=2, late_30_59=3, late_60_89=1, late_90=2),
    "Borderline (the models disagree)": dict(revolving_utilization=95, monthly_income=4200, monthly_debt=1900, open_credit_lines=6,
                                             real_estate_loans=0, age=29, dependents=0, late_30_59=1, late_60_89=0, late_90=0),
}


def to_frame(values: dict) -> pd.DataFrame:
    """One applicant as a one row frame with the column types the models expect."""
    row = dict(values)
    row["revolving_utilization"] = row["revolving_utilization"] / 100
    return pd.DataFrame([row])[FEATURES].astype({f: "int64" if f in INTEGER_FEATURES else "float64" for f in FEATURES})
