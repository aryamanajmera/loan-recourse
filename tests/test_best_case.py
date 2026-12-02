"""The best case check: move everything an applicant may change as far as it can go, then
look at the risk once.

For the model with monotonic rules that one prediction is a proof. Its risk can only fall as
card utilization and debt payments fall and income rises, so nothing inside an applicant's
permitted range is safer than the best case. If the best case is still declined, no
suggestion exists. The other models make no such promise and the last tests here show the
check going wrong for them.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

from src.best_case import best_case, best_case_fails
from src.config import ACTIONABLE, BASE_MODELS, FEATURES, INTEGER_FEATURES, SAFETY_MARGIN
from src.examples import EXAMPLES, to_frame
from src.recourse import p_default, permitted_range, suggest

CHANGEABLE = list(ACTIONABLE)
LOCKED = [feature for feature in FEATURES if feature not in ACTIONABLE]
RULES_MODEL = "gradient_boosting_monotone"

# Made up applicants, written like the ones in src/examples.py (utilization as a percent).
NO_WAY_OUT = dict(revolving_utilization=85, monthly_income=2500, monthly_debt=900, open_credit_lines=3,
                  real_estate_loans=0, age=24, dependents=2, late_30_59=3, late_60_89=2, late_90=3)
NOTHING_TO_CHANGE = dict(revolving_utilization=0, monthly_income=0, monthly_debt=0, open_credit_lines=3,
                         real_estate_loans=0, age=25, dependents=0, late_30_59=2, late_60_89=1, late_90=1)
# Plain XGBoost approves this one once cards and debt are paid off, unless income rises as well.
RAISE_HURTS = dict(revolving_utilization=95, monthly_income=5000, monthly_debt=1500, open_credit_lines=4,
                   real_estate_loans=0, age=65, dependents=0, late_30_59=1, late_60_89=1, late_90=1)

# Where to look inside a permitted range. Each row is one point and each number says how far
# one feature has moved: 0 is where the applicant stands and 1 is the far end. The first
# eight rows are the corners of the range and the rest are random.
SHARES = np.vstack([
    list(itertools.product([0.0, 1.0], repeat=len(CHANGEABLE))),
    np.random.default_rng(1).uniform(size=(40, len(CHANGEABLE))),
])


def made_up_applicants(n: int, seed: int = 0) -> pd.DataFrame:
    """Random applicants drawn from plain ranges. None of them are rows from the dataset."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "revolving_utilization": rng.uniform(0, 1.2, n).round(2),
        "monthly_income": rng.choice([0, 1500, 2500, 3500, 4200, 5400, 7000, 9500, 15000], n),
        "monthly_debt": rng.choice([0, 300, 800, 1500, 1900, 3000, 6000], n),
        "open_credit_lines": rng.integers(0, 20, n),
        "real_estate_loans": rng.integers(0, 4, n),
        "age": rng.integers(21, 80, n),
        "dependents": rng.integers(0, 5, n),
        "late_30_59": rng.integers(0, 4, n),
        "late_60_89": rng.integers(0, 3, n),
        "late_90": rng.integers(0, 3, n),
    })
    return frame[FEATURES].astype({f: "int64" if f in INTEGER_FEATURES else "float64" for f in FEATURES})


def far_ends(applicants: pd.DataFrame) -> pd.DataFrame:
    """The far end of every permitted range, read from recourse.permitted_range. A feature
    with no room to move stays where it is."""
    far = applicants[CHANGEABLE].copy()
    for index, x in applicants.iterrows():
        for feature, (low, high) in permitted_range(x).items():
            far.loc[index, feature] = low if ACTIONABLE[feature] == "down" else high
    return far


def points_in_range(applicants: pd.DataFrame) -> pd.DataFrame:
    """One point per row of SHARES for every applicant, all inside that applicant's permitted range."""
    points = applicants.loc[applicants.index.repeat(len(SHARES))].copy()
    start = points[CHANGEABLE].to_numpy()
    end = far_ends(applicants).loc[points.index].to_numpy()
    share = np.tile(SHARES, (len(applicants), 1))
    points[CHANGEABLE] = np.where(share == 1, end, start + share * (end - start))
    return points


def undercut(model, applicants: pd.DataFrame) -> np.ndarray:
    """For each applicant, how far the safest point tried in the permitted range gets below
    the risk at the best case. Zero or less means no point tried is safer than the best case."""
    inside = p_default(model, points_in_range(applicants)).astype(float).reshape(len(applicants), len(SHARES))
    at_best = p_default(model, best_case(applicants)).astype(float)
    return at_best - inside.min(axis=1)


class FixedRisk:
    """Stands in for a model. It gives everyone the same risk, so a test can put that risk
    exactly where it wants it."""

    def __init__(self, risk: float):
        self.risk = risk

    def predict_proba(self, X):
        risk = np.full(len(X), self.risk)
        return np.column_stack([1 - risk, risk])


class ApprovesOnly:
    """Stands in for a model. Risk is 0 for rows with exactly these values and 1 for anything else."""

    def __init__(self, **values):
        self.values = values

    def predict_proba(self, X):
        match = np.all([np.isclose(X[feature], value) for feature, value in self.values.items()], axis=0)
        risk = np.where(match, 0.0, 1.0)
        return np.column_stack([1 - risk, risk])


@pytest.fixture
def several():
    """Six applicants in one frame, with an index that is deliberately not 0 to 5."""
    rows = [*EXAMPLES.values(), NO_WAY_OUT, NOTHING_TO_CHANGE]
    frame = pd.concat([to_frame(values) for values in rows])
    frame.index = [50, 10, 40, 20, 60, 30]
    return frame


@pytest.fixture
def crowd():
    return made_up_applicants(300)


# ---------------------------------------------------------------------------
# best_case
# ---------------------------------------------------------------------------

def test_best_case_of_a_known_applicant():
    best = best_case(to_frame(EXAMPLES["Maxed out cards"])).iloc[0]
    assert best["revolving_utilization"] == 0
    assert best["monthly_debt"] == 0
    assert best["monthly_income"] == pytest.approx(6300)  # 4200 plus the 50% a suggestion may ask for


def test_best_case_is_the_far_end_of_every_permitted_range(several, crowd):
    """The search and the proof have to agree on where the edge of the range is."""
    for applicants in (several, crowd):
        expected = far_ends(applicants)
        pd.testing.assert_frame_equal(best_case(applicants)[CHANGEABLE], expected)


def test_best_case_leaves_locked_features_alone(several):
    expected = several[LOCKED].copy()
    pd.testing.assert_frame_equal(best_case(several)[LOCKED], expected)


def test_best_case_keeps_columns_types_and_index(several):
    columns, types, index = list(several.columns), several.dtypes.copy(), several.index.copy()
    best = best_case(several)
    assert list(best.columns) == columns
    assert best.dtypes.equals(types)
    assert best.index.equals(index)


def test_best_case_does_not_change_its_input(several):
    before = several.copy(deep=True)
    best_case(several)
    pd.testing.assert_frame_equal(several, before)


def test_best_case_treats_every_row_on_its_own(several):
    one_at_a_time = pd.concat([best_case(several.iloc[[i]]) for i in range(len(several))])
    pd.testing.assert_frame_equal(best_case(several), one_at_a_time)


def test_with_nothing_to_change_the_best_case_is_the_applicant():
    applicant = to_frame(NOTHING_TO_CHANGE)
    pd.testing.assert_frame_equal(best_case(applicant), to_frame(NOTHING_TO_CHANGE))


# ---------------------------------------------------------------------------
# best_case_fails, with stand-in models so the risk is known exactly
# ---------------------------------------------------------------------------

CUTOFF = 0.2
BAR = CUTOFF - SAFETY_MARGIN  # the same bar every suggestion has to clear in recourse.refine


@pytest.mark.parametrize("risk, fails", [
    (0.0, False),
    (BAR - 1e-9, False),                 # just under the bar
    (BAR, True),                         # on the bar is not under it
    (CUTOFF - SAFETY_MARGIN / 2, True),  # below the cutoff but inside the safety margin
    (CUTOFF, True),
    (1.0, True),
], ids=["zero risk", "just under the bar", "on the bar", "inside the safety margin", "on the cutoff", "certain default"])
def test_the_bar_is_the_cutoff_minus_the_safety_margin(risk, fails):
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    assert best_case_fails(FixedRisk(risk), CUTOFF, applicant).tolist() == [fails]


def test_the_model_is_asked_about_the_best_case_not_the_applicant():
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    only_the_best_case = ApprovesOnly(revolving_utilization=0, monthly_debt=0, monthly_income=6300)
    only_as_they_are = ApprovesOnly(revolving_utilization=0.95, monthly_debt=1900, monthly_income=4200)
    assert best_case_fails(only_the_best_case, CUTOFF, applicant).tolist() == [False]
    assert best_case_fails(only_as_they_are, CUTOFF, applicant).tolist() == [True]


def test_one_answer_per_applicant(models, meta, several):
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    one_at_a_time = [bool(best_case_fails(model, cutoff, several.iloc[[i]])[0]) for i in range(len(several))]
    together = best_case_fails(model, cutoff, several)
    assert isinstance(together, np.ndarray)
    assert together.dtype == bool
    assert together.shape == (len(several),)
    assert together.tolist() == one_at_a_time


# ---------------------------------------------------------------------------
# The model with monotonic rules: here the check is a proof
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("values, fails", [
    (EXAMPLES["Maxed out cards"], False),
    (EXAMPLES["History of late payments"], False),  # a way out exists, even if it asks for a lot
    (NO_WAY_OUT, True),
], ids=["maxed out cards", "history of late payments", "no way out"])
def test_known_answers_for_the_rules_model(values, fails, models, meta):
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    applicant = to_frame(values)
    assert p_default(model, applicant)[0] >= cutoff  # declined to begin with
    assert best_case_fails(model, cutoff, applicant).tolist() == [fails]


def test_nothing_in_the_permitted_range_beats_the_best_case(models, several, crowd):
    """The claim the proof rests on. If one point inside the range were safer than the best
    case, a failing best case would prove nothing."""
    applicants = pd.concat([several, crowd], ignore_index=True)
    assert undercut(models[RULES_MODEL], applicants).max() <= 1e-9


def test_the_random_search_finds_nothing_when_the_best_case_fails(models, meta, explainers, crowd):
    """Every suggestion the random search returns is checked against the model, so a single
    one here would show the proof is wrong."""
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    declined = p_default(model, crowd) >= cutoff
    no_way_out = crowd[declined & best_case_fails(model, cutoff, crowd)]
    assert len(no_way_out) >= 10  # enough of them for the test to mean something
    for i in range(10):
        applicant = no_way_out.iloc[[i]]
        assert len(suggest(model, cutoff, meta, explainers[RULES_MODEL], applicant, seed=i)) == 0


# ---------------------------------------------------------------------------
# The other models: here it is not
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", BASE_MODELS)
def test_models_without_the_rules_can_beat_their_best_case(name, models, crowd):
    """The check above has to be able to fail, otherwise passing it means nothing."""
    assert undercut(models[name], crowd).max() > 0.01


def test_for_plain_xgboost_a_failing_best_case_proves_nothing(models, meta):
    """Paying off cards and debt gets this applicant approved. The best case adds a 50% raise
    on top and plain XGBoost reads that as riskier, enough to decline again."""
    model, cutoff = models["gradient_boosting"], meta["thresholds"]["gradient_boosting"]
    applicant = to_frame(RAISE_HURTS)
    paid_off = applicant.assign(revolving_utilization=0.0, monthly_debt=0.0)
    assert p_default(model, paid_off)[0] < cutoff - SAFETY_MARGIN
    assert best_case_fails(model, cutoff, applicant).tolist() == [True]
