"""Every suggestion the random search returns has to keep these promises, for every model.

The app shows the suggestions of the grid search, which is held to the same promises in
test_search.py.
"""
import pytest

from src.config import ACTIONABLE, FEATURES, MAX_INCREASE, MODEL_NAMES, SAFETY_MARGIN
from src.examples import EXAMPLES, to_frame
from src.recourse import suggest
from src.shared import p_default

LOCKED = [feature for feature in FEATURES if feature not in ACTIONABLE]
ALL_MODELS = pytest.mark.parametrize("name", list(MODEL_NAMES))


@pytest.fixture(scope="module")
def suggestions(models, meta, explainers, declined):
    return {name: suggest(models[name], meta["thresholds"][name], meta, explainers[name], declined) for name in MODEL_NAMES}


@ALL_MODELS
def test_the_example_is_declined_and_gets_suggestions(name, models, meta, declined, suggestions):
    assert p_default(models[name], declined)[0] >= meta["thresholds"][name]
    assert 1 <= len(suggestions[name]) <= 3


@ALL_MODELS
def test_every_suggestion_flips_the_decision(name, models, meta, suggestions):
    risk_after = p_default(models[name], suggestions[name])
    assert (risk_after < meta["thresholds"][name] - SAFETY_MARGIN + 1e-12).all()


@ALL_MODELS
def test_locked_features_never_change(name, declined, suggestions):
    for feature in LOCKED:
        assert (suggestions[name][feature] == declined[feature].iloc[0]).all(), feature


@ALL_MODELS
def test_changes_only_go_the_allowed_way(name, declined, suggestions):
    before, after = declined.iloc[0], suggestions[name]
    assert (after["revolving_utilization"] <= before["revolving_utilization"]).all()
    assert (after["monthly_debt"] <= before["monthly_debt"]).all()
    assert (after["monthly_income"] >= before["monthly_income"]).all()
    assert (after["monthly_income"] <= before["monthly_income"] * (1 + MAX_INCREASE) + 1e-6).all()
    assert (after[list(ACTIONABLE)] >= 0).all().all()


@ALL_MODELS
def test_options_are_different_from_each_other(name, suggestions):
    assert not suggestions[name][list(ACTIONABLE)].duplicated().any()


@ALL_MODELS
def test_same_input_gives_the_same_suggestions(name, models, meta, explainers, declined, suggestions):
    again = suggest(models[name], meta["thresholds"][name], meta, explainers[name], declined)
    assert again[list(ACTIONABLE)].equals(suggestions[name][list(ACTIONABLE)])


def test_no_recourse_is_handled_without_crashing(models, meta, explainers):
    """With several late payments on file, plain XGBoost has nothing realistic to offer."""
    applicant = to_frame(EXAMPLES["History of late payments"])
    name = "gradient_boosting"
    result = suggest(models[name], meta["thresholds"][name], meta, explainers[name], applicant)
    assert len(result) == 0
