import pytest

from src.effort import WEIGHTS, effort_score

BEFORE = {"revolving_utilization": 0.95, "monthly_debt": 1900.0, "monthly_income": 4200.0}


def test_no_change_costs_nothing():
    assert effort_score(BEFORE, dict(BEFORE), {}) == 0


def test_a_raise_is_measured_as_a_share_of_current_income():
    after = {**BEFORE, "monthly_income": 5660.0}
    assert effort_score(BEFORE, after, {}) == pytest.approx(WEIGHTS["monthly_income"] * 1460 / 4200)


def test_a_bigger_change_takes_more_effort():
    small = effort_score(BEFORE, {**BEFORE, "revolving_utilization": 0.80}, {})
    large = effort_score(BEFORE, {**BEFORE, "revolving_utilization": 0.50}, {})
    assert 0 < small < large


def test_the_same_raise_is_harder_on_a_lower_income():
    low = effort_score({**BEFORE, "monthly_income": 2000.0}, {**BEFORE, "monthly_income": 2500.0}, {})
    high = effort_score({**BEFORE, "monthly_income": 8000.0}, {**BEFORE, "monthly_income": 8500.0}, {})
    assert low > high


def test_other_weights_can_be_passed_in():
    after = {**BEFORE, "monthly_debt": 950.0}
    assert effort_score(BEFORE, after, {}, {**WEIGHTS, "monthly_debt": 10}) == pytest.approx(10 * 0.5)


def test_starting_from_zero_does_not_divide_by_zero():
    start = {**BEFORE, "monthly_income": 0.0}
    assert effort_score(start, {**start, "monthly_income": 500.0}, {}) > 0
