"""The model with monotonic rules must never move risk the wrong way."""
import pandas as pd
import pytest

from src.check_rules import SWEEPS, wrong_way_moves
from src.examples import EXAMPLES, to_frame


@pytest.mark.parametrize("feature", list(SWEEPS))
def test_rules_model_never_moves_the_wrong_way(feature, models):
    applicants = pd.concat([to_frame(values) for values in EXAMPLES.values()], ignore_index=True)
    worst = wrong_way_moves(models["gradient_boosting_monotone"], applicants, feature)
    assert worst.max() <= 1e-9


def test_plain_xgboost_does_break_the_rules(models):
    """The check has to be able to fail, otherwise passing it means nothing."""
    applicants = pd.concat([to_frame(values) for values in EXAMPLES.values()], ignore_index=True)
    worst = max(wrong_way_moves(models["gradient_boosting"], applicants, feature).max() for feature in SWEEPS)
    assert worst > 0.01
