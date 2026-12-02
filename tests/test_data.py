"""Cleaning and feature engineering, checked on a tiny hand made table."""
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, RENAME, TARGET
from src.data import clean, fill_missing
from src.features import add_features


@pytest.fixture
def raw():
    rows = [
        # default, utilization, age, late 30-59, debt ratio, income, open lines, late 90, real estate, late 60-89, dependents
        [0, 0.30, 45, 0, 0.50, 4000.0, 5, 0, 1, 0, 2.0],     # ordinary row
        [1, 9.00, 30, 1, 0.25, 2000.0, 3, 0, 0, 0, 0.0],     # utilization far above the cap
        [0, 0.10, 50, 0, 1200.0, np.nan, 4, 0, 1, 0, np.nan],  # income missing: debt ratio holds a raw amount
        [0, 0.20, 0, 0, 0.10, 3000.0, 2, 0, 0, 0, 1.0],      # impossible age
        [1, 0.90, 40, 98, 0.10, 3000.0, 2, 98, 0, 98, 1.0],  # 98 is a code, not a count
    ]
    return pd.DataFrame(rows, columns=list(RENAME)).rename(columns=RENAME)


def test_bad_rows_are_dropped_and_counted(raw):
    cleaned, report = clean(raw)
    assert len(cleaned) == 3
    assert report["dropped_age_under_18"] == 1
    assert report["dropped_coded_late_counts"] == 1


def test_monthly_debt_is_rebuilt_from_the_ratio(raw):
    cleaned, _ = clean(raw)
    assert list(cleaned.columns) == [TARGET, *FEATURES]
    assert cleaned["monthly_debt"].tolist() == [2000.0, 500.0, 1200.0]  # 0.5 x 4000, 0.25 x 2000, raw amount


def test_utilization_is_capped(raw):
    cleaned, report = clean(raw)
    assert cleaned["revolving_utilization"].max() == 2.0
    assert report["utilization_capped"] == 1


def test_missing_values_are_filled_with_the_given_medians(raw):
    cleaned, _ = clean(raw)
    filled = fill_missing(cleaned, {"monthly_income": 5400.0, "dependents": 0.0})
    assert not filled.isna().any().any()
    assert filled["monthly_income"].iloc[2] == 5400.0
    assert filled["dependents"].dtype.kind == "i"


def test_feature_engineering_adds_columns_and_leaves_the_input_alone(raw):
    cleaned, _ = clean(raw)
    X = fill_missing(cleaned, {"monthly_income": 5400.0, "dependents": 0.0})[FEATURES]
    before = X.copy()
    out = add_features(X)
    assert X.equals(before)
    assert {"debt_to_income", "income_per_person", "total_late", "ever_late"} <= set(out.columns)
    assert out["debt_to_income"].iloc[0] == pytest.approx(0.5)
