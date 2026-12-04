"""The exhaustive search: check every combination on a grid, then keep the promises every
suggestion has to keep.

A random search can only report what it happened to find. A grid can say more: at its
resolution nothing was missed. These tests cover the grid itself, the two steps that thin
it out and sharpen it, the rule that picks the few options an applicant is shown and what
each one is called, the bar the search shares with the best case check and the promise that
the search and the proof never disagree for the model with monotonic rules.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

from helpers import (
    ALMOST_UNDER_PLAIN, ALMOST_UNDER_RULES, CHANGEABLE, LOCKED, NO_WAY_OUT, NOTHING_TO_CHANGE, ODD_NUMBERS, RAISE_HURTS,
    RULES_MODEL, ApprovesOnly, ApprovesWhen, CountsRows, FixedRisk, far_ends,
)
from src import recourse
from src.best_case import best_case, best_case_fails, clears_bar
from src.config import ACTIONABLE, MAX_INCREASE, MIN_SAVING, MODEL_NAMES, ROUND_TO, SAFETY_MARGIN
from src.examples import EXAMPLES, to_frame
from src.recourse import p_default
from src.search import (
    FINE_STEPS, STEPS, card_names, extra_steps, grid, ladders, lowest_risk, obeys_rules, options, pick_distinct, shortlist,
    suggest, unbeaten,
)

ALL_MODELS = pytest.mark.parametrize("name", list(MODEL_NAMES))
CUTOFF = 0.2
BAR = CUTOFF - SAFETY_MARGIN  # stand-in models are held to this bar


def one_by_one(applicants: pd.DataFrame):
    """Each applicant as a one row frame, which is what the search takes."""
    return [applicants.iloc[[i]] for i in range(len(applicants))]


# ---------------------------------------------------------------------------
# The ladders and the grid
# ---------------------------------------------------------------------------

def test_a_ladder_runs_from_the_applicant_to_the_far_end_of_the_range(several, crowd):
    for applicants in (several, crowd.head(40)):
        far = far_ends(applicants)
        for index, x in applicants.iterrows():
            for feature, values in ladders(x, steps=11).items():
                assert values[0] == x[feature]
                assert values[-1] == far.loc[index, feature]
                assert len(values) <= 11
                moves = np.diff(values)
                assert (moves < 0).all() if ACTIONABLE[feature] == "down" else (moves > 0).all()


def test_ladder_values_are_rounded_like_suggestions():
    x = to_frame(ODD_NUMBERS).iloc[0]
    for feature, values in ladders(x).items():
        assert len(values) == STEPS
        # the two ends are the applicant's own value and the edge of the range, which stay as they are
        in_steps = values[1:-1] / ROUND_TO[feature]
        assert np.allclose(in_steps, np.round(in_steps), atol=1e-6), feature


def test_a_narrow_range_is_tried_at_every_value_a_suggestion_could_show():
    """From 30% utilization down to 0 the ladder steps are smaller than the 1% a suggestion
    is rounded to, so the ladder is every whole percent."""
    x = to_frame({**EXAMPLES["Maxed out cards"], "revolving_utilization": 30}).iloc[0]
    assert np.allclose(ladders(x)["revolving_utilization"], np.arange(30, -1, -1) / 100)


def test_the_grid_is_every_combination_of_the_ladder_values(several):
    for applicant in one_by_one(several):
        values = ladders(applicant.iloc[0], steps=7)
        points = grid(applicant, steps=7)
        assert len(points) == np.prod([len(ladder) for ladder in values.values()])
        assert set(map(tuple, points[CHANGEABLE].to_numpy())) == set(itertools.product(*values.values()))


def test_the_grid_starts_at_the_applicant_and_ends_at_the_best_case(several, crowd):
    """The proof looks at the best case and nothing else, so the grid has to contain it."""
    for applicant in one_by_one(several) + one_by_one(crowd.head(40)):
        points = grid(applicant, steps=5)
        first, last = points.iloc[[0]], points.iloc[[-1]].reset_index(drop=True)
        pd.testing.assert_frame_equal(first, applicant.reset_index(drop=True))
        pd.testing.assert_frame_equal(last, best_case(applicant).reset_index(drop=True))


def test_the_grid_stays_in_range_and_leaves_locked_features_alone(several):
    for applicant in one_by_one(several):
        x, points = applicant.iloc[0], grid(applicant, steps=9)
        assert points.dtypes.equals(applicant.dtypes)
        assert (points[LOCKED] == x[LOCKED]).all().all()
        for feature, direction in ACTIONABLE.items():
            low, high = (0, x[feature]) if direction == "down" else (x[feature], x[feature] * (1 + MAX_INCREASE))
            assert points[feature].between(low, high).all(), feature


def test_an_applicant_who_already_clears_the_bar_gets_no_suggestion(models, meta):
    applicant = to_frame(EXAMPLES["Solid record"])
    for name in MODEL_NAMES:
        model, cutoff = models[name], meta["thresholds"][name]
        assert clears_bar(p_default(model, applicant), cutoff).all()
        assert options(model, cutoff, meta, applicant, steps=5).empty
        assert suggest(model, cutoff, meta, None, applicant, steps=5).empty


def test_with_nothing_to_change_there_is_one_grid_point_and_no_suggestion(models, meta):
    applicant = to_frame(NOTHING_TO_CHANGE)
    assert len(grid(applicant)) == 1
    for name in MODEL_NAMES:
        assert suggest(models[name], meta["thresholds"][name], meta, None, applicant).empty


# ---------------------------------------------------------------------------
# unbeaten: drop every point that another approved point beats on every feature
# ---------------------------------------------------------------------------

def unbeaten_the_slow_way(clears: np.ndarray) -> np.ndarray:
    """The definition, one point at a time."""
    out = np.zeros_like(clears)
    cleared = np.argwhere(clears)
    for point in cleared:
        asks_no_more = (cleared <= point).all(axis=1)
        out[tuple(point)] = asks_no_more.sum() == 1  # nothing but the point itself
    return out


def test_unbeaten_on_a_small_example():
    """Rows ask for more of one feature going down and columns ask for more of another going right."""
    clears = np.array([[0, 0, 1],
                       [0, 1, 1],
                       [1, 1, 1]], dtype=bool)
    expected = np.array([[0, 0, 1],
                         [0, 1, 0],
                         [1, 0, 0]], dtype=bool)
    before = clears.copy()
    assert (unbeaten(clears) == expected).all()
    assert (clears == before).all()  # the input is left as it was


@pytest.mark.parametrize("shape", [(6, 5, 4), (7, 1, 3), (1, 9, 1), (1, 1, 1), (4, 4, 4)])
@pytest.mark.parametrize("share_cleared", [0.0, 0.05, 0.3, 0.9, 1.0])
def test_unbeaten_matches_its_definition(shape, share_cleared):
    rng = np.random.default_rng(3)
    for _ in range(20):
        clears = rng.uniform(size=shape) < share_cleared
        assert (unbeaten(clears) == unbeaten_the_slow_way(clears)).all()


# ---------------------------------------------------------------------------
# pick_distinct: the rule the random search uses to keep options really different
# ---------------------------------------------------------------------------

def walk_in_refine(change: np.ndarray, k: int) -> list:
    """The loop recourse.refine runs, copied here so the fast version can be checked against it."""
    keep = []
    for i in range(len(change)):
        same_features = any(((change[i] > 1e-9) == (change[j] > 1e-9)).all() for j in keep)
        redundant = any(not (change[i] < (1 - MIN_SAVING) * change[j]).any() for j in keep)
        if not same_features and not redundant:
            keep.append(i)
        if len(keep) == k:
            break
    return keep


def test_pick_distinct_on_small_examples():
    """Columns are how far card utilization, debt payments and income move."""
    pay_down_cards = [0.30, 0, 0]
    assert pick_distinct(np.array([pay_down_cards, [0.40, 0, 0]]), 3) == [0]      # the same features again
    assert pick_distinct(np.array([pay_down_cards, [0.29, 0, 50]]), 3) == [0]     # the same advice with an extra step
    assert pick_distinct(np.array([pay_down_cards, [0.20, 0, 500]]), 3) == [0, 1]  # a third less to pay down
    four = np.array([pay_down_cards, [0, 900, 0], [0, 0, 800], [0.10, 400, 0]])
    assert pick_distinct(four, 3) == [0, 1, 2]                                     # stops at k
    assert pick_distinct(four[:0], 3) == []


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_pick_distinct_matches_the_walk_in_refine(k):
    rng = np.random.default_rng(k)
    sizes = np.array([0, 0, 1, 2, 4, 5, 8, 10])  # few values, so ties and exact 20% savings come up often
    for _ in range(300):
        change = rng.choice(sizes, size=(rng.integers(1, 40), 3)) * np.array([0.01, 10.0, 10.0])
        assert pick_distinct(change, k) == walk_in_refine(change, k)


# ---------------------------------------------------------------------------
# extra_steps: is one option the advice of another with extra steps
# ---------------------------------------------------------------------------

def is_extra_steps(longer: np.ndarray, shorter: np.ndarray) -> bool:
    """The definition, for one pair of options."""
    changed_by_longer, changed_by_shorter = set(np.flatnonzero(longer > 1e-9)), set(np.flatnonzero(shorter > 1e-9))
    saves = any(longer[feature] <= (1 - MIN_SAVING) * shorter[feature] + 1e-9 for feature in changed_by_shorter)
    return changed_by_longer > changed_by_shorter and not saves


def test_extra_steps_on_small_examples():
    """Columns are how far card utilization, debt payments and income move."""
    pay_down_cards = [0.30, 0, 0]

    def is_the_first_with_extra_steps(option):
        both = extra_steps(np.array([pay_down_cards, option], dtype=float))
        assert not both[0, 1] and not both[0, 0] and not both[1, 1]
        return bool(both[1, 0])

    assert is_the_first_with_extra_steps([0.29, 0, 50])       # nearly as much to pay down plus a raise
    assert is_the_first_with_extra_steps([0.30, 900, 600])
    assert not is_the_first_with_extra_steps([0.20, 0, 500])  # a third less to pay down
    assert not is_the_first_with_extra_steps([0.40, 0, 0])    # the same feature and nothing more
    assert not is_the_first_with_extra_steps([0, 900, 0])     # another feature altogether
    assert not is_the_first_with_extra_steps([0, 900, 600])

    cards_and_debt = np.array([[0.17, 170, 0], [0.17, 150, 30], [0.17, 110, 130], [0.10, 170, 0]])
    assert extra_steps(cards_and_debt)[:, 0].tolist() == [False, True, False, False]  # $110 is a third less than $170
    assert extra_steps(cards_and_debt[:0]).shape == (0, 0)


def test_exactly_20_percent_less_counts_as_a_saving():
    """8 points is exactly 20% less than 10. Worked out from the applicant's own value the
    two numbers carry rounding noise, which must not decide the answer."""
    assert MIN_SAVING == 0.2
    for start in (0.95, 0.57, 0.3, 1.13):
        ten_points, eight_points, nine_points = (start - (start - points / 100) for points in (10, 8, 9))
        change = np.array([[ten_points, 0, 0], [eight_points, 0, 330], [nine_points, 0, 330]])
        assert extra_steps(change)[:, 0].tolist() == [False, False, True], start


def test_extra_steps_matches_its_definition():
    rng = np.random.default_rng(5)
    sizes = np.array([0, 0, 1, 2, 4, 5, 8, 10])  # few values, so exact 20% savings come up often
    for _ in range(200):
        change = rng.choice(sizes, size=(rng.integers(1, 25), 3)) * np.array([0.01, 10.0, 10.0])
        expected = [[is_extra_steps(longer, shorter) for shorter in change] for longer in change]
        assert extra_steps(change).tolist() == expected


# ---------------------------------------------------------------------------
# shortlist: the few options an applicant is shown out of everything the search found
# ---------------------------------------------------------------------------

def shortlist_the_slow_way(change: np.ndarray, distance: np.ndarray, effort: np.ndarray, k: int) -> list:
    """The rule, one option at a time."""
    if len(change) == 0 or k < 1:
        return []
    everyone = range(len(change))
    features = [set(np.flatnonzero(row > 1e-9)) for row in change]

    def same_advice(i, j):
        longer_version = is_extra_steps(change[i], change[j]) or is_extra_steps(change[j], change[i])
        return features[i] == features[j] or longer_version

    left_out = set()
    for features_changed in (2, 3):  # simpler options first
        left_out |= {i for i in everyone if len(features[i]) == features_changed
                     and any(is_extra_steps(change[i], change[j]) for j in everyone if j not in left_out)}

    closest = min((i for i in everyone if distance[i] <= min(distance) + 1e-9), key=lambda i: (effort[i], i))
    keep = [closest]
    if k >= 2 and effort[closest] > min(effort) + 1e-9:
        keep.append(min((i for i in everyone if effort[i] <= min(effort) + 1e-9), key=lambda i: (distance[i], i)))
    for i in sorted(everyone, key=lambda i: (distance[i], i)):
        if len(keep) == k:
            break
        if i not in keep and i not in left_out and not any(same_advice(i, j) for j in keep):
            keep.append(i)
    return sorted(keep, key=lambda i: (distance[i], i))


def pick(options: list, k: int = 3) -> list:
    """shortlist() for options written as (cards, debt, income, distance, effort)."""
    table = np.array(options, dtype=float).reshape(-1, 5)
    return shortlist(table[:, :3], table[:, 3], table[:, 4], k)


#                  cards  debt  income  distance  effort
PAY_OFF_DEBT    = (0,     1900, 0,      1.73,     2.00)
A_BIT_OF_ALL    = (0.23,  190,  630,    2.12,     0.89)
CARDS_AND_DEBT  = (0.22,  800,  0,      2.23,     1.07)
PAY_DOWN_CARDS  = (0.37,  0,    0,      2.52,     0.39)


def test_the_closest_and_the_easiest_come_first_then_the_closest_that_differs():
    """The closest option is the hardest of these four and the easiest is the farthest."""
    four = [PAY_OFF_DEBT, A_BIT_OF_ALL, CARDS_AND_DEBT, PAY_DOWN_CARDS]
    assert pick(four, k=1) == [0]
    assert pick(four, k=2) == [0, 3]
    assert pick(four, k=3) == [0, 1, 3]
    assert pick(four, k=4) == pick(four, k=9) == [0, 1, 2, 3]
    assert pick(four, k=0) == pick([], k=3) == []
    assert pick_distinct(np.array(four)[:, :3], 3) == [0, 1, 2]  # the three closest never reach the easiest


def test_one_option_can_be_both_the_closest_and_the_easiest():
    three = [(0.10, 0, 0, 0.68, 0.11), (0, 1690, 0, 1.54, 1.78), (0, 540, 2100, 1.75, 2.07)]
    assert pick(three, k=1) == [0]
    assert pick(three, k=2) == [0, 1]
    assert pick(three, k=3) == [0, 1, 2]


def test_the_closest_and_the_easiest_are_shown_even_when_they_are_the_same_advice():
    assert pick([(0.10, 800, 0, 1.0, 2.0), (0.40, 100, 0, 2.0, 0.5)]) == [0, 1]    # the same two features
    assert pick([(0.12, 0, 40, 0.82, 0.16), (0.14, 0, 0, 0.93, 0.14)]) == [0, 1]  # the second with a small raise


def test_an_option_that_is_the_same_advice_as_one_shown_is_passed_over():
    shown = (0.30, 0, 0, 1.0, 0.3)  # the closest and the easiest
    something_else = (0, 0, 900, 2.0, 3.0)
    assert pick([shown, (0.29, 0, 50, 1.1, 0.4), something_else]) == [0, 2]   # the one shown with an extra step
    assert pick([shown, (0.20, 0, 500, 1.2, 0.9), something_else], k=2) == [0, 1]  # a third less to pay down
    two_features = (0.10, 800, 0, 1.0, 1.0)
    assert pick([two_features, (0.30, 200, 0, 1.5, 1.2), something_else]) == [0, 2]  # the same two features again


def test_the_short_version_of_an_option_shown_is_passed_over_too():
    """The closest option has to be shown. Its short version next to it would be the same advice twice."""
    closest, short_version, easiest = (0.17, 150, 30, 1.3128, 0.50), (0.17, 170, 0, 1.3131, 0.51), (0, 0, 400, 2.0, 0.2)
    assert pick([closest, short_version, easiest]) == [0, 2]


def test_no_option_is_shown_next_to_a_version_of_itself_with_extra_steps():
    """The closest option is always shown, here although it is the easiest one with extra
    steps. The option in between is the closest with a raise on top, so it is not shown
    next to it."""
    closest, with_a_raise, easiest = (0.60, 9, 0, 1.0, 2.6), (0.52, 9, 850, 3.0, 2.9), (0.73, 0, 0, 5.0, 0.73)
    assert pick([closest, with_a_raise, easiest]) == [0, 2]
    assert pick([with_a_raise, easiest]) == [0, 1]  # without the closest it is different advice from the easiest


def test_a_longer_version_gives_way_to_the_simpler_option():
    """The second option is the third with $20 less debt to pay off and a $30 raise. The
    simpler one is shown, where the walk of the random search shows both."""
    four = [(0.04, 0, 1470, 1.15, 1.09), (0.17, 150, 30, 1.3128, 0.3583), (0.17, 170, 0, 1.3131, 0.3579),
            (0.22, 0, 0, 1.50, 0.23)]
    assert pick(four) == [0, 2, 3]
    assert pick_distinct(np.array(four)[:, :3], 3) == [0, 1, 2]


def test_an_option_is_only_left_out_because_of_one_that_is_not_left_out_itself():
    """The second option is the third with extra steps and the third is the last with extra
    steps. Next to the last one the second is still different advice: 52 points to pay
    down where the last asks for 73."""
    closest, cards_debt_income, cards_and_debt, cards = (0, 500, 0, 1.0, 3.0), (0.52, 9, 850, 4.06, 2.9), \
        (0.60, 9, 0, 4.10, 2.6), (0.73, 0, 0, 4.97, 0.73)
    longer = extra_steps(np.array([closest, cards_debt_income, cards_and_debt, cards])[:, :3])
    assert longer[1, 2] and longer[2, 3] and not longer[1, 3]
    assert pick([closest, cards_debt_income, cards_and_debt, cards]) == [0, 1, 3]
    assert pick([closest, cards_and_debt, cards]) == [0, 2]


def test_ties_go_to_the_easier_and_then_the_closer_option():
    equally_close = [(0.30, 0, 0, 2.0, 0.9), (0, 600, 0, 2.0, 0.5)]
    assert pick(equally_close, k=1) == [1]
    assert pick(equally_close, k=3) == [0, 1]
    equally_easy = [(0, 0, 500, 1.0, 0.8), (0, 300, 0, 3.0, 0.3), (0.20, 0, 0, 2.0, 0.3)]
    assert pick(equally_easy, k=2) == [0, 2]


def test_rounding_noise_does_not_make_two_options_out_of_one():
    """A distance or an effort that differs in the twelfth decimal is the same number."""
    noise = 1e-12
    assert pick([(0.30, 0, 0, 2.0, 0.9), (0, 600, 0, 2.0 + noise, 0.5)], k=1) == [1]  # equally close, so the easier
    # the closest is as easy as any, so it is both and the second place goes to different advice
    assert pick([(0.30, 0, 0, 1.0, 0.5 + noise), (0.40, 0, 0, 2.0, 0.5), (0, 0, 900, 3.0, 2.0)], k=2) == [0, 2]
    assert pick([(0, 0, 500, 1.0, 0.8), (0, 300, 0, 3.0, 0.3), (0.20, 0, 0, 2.0, 0.3 + noise)], k=2) == [0, 2]


def test_shortlist_does_not_depend_on_the_order_of_the_options():
    four = np.array([PAY_OFF_DEBT, A_BIT_OF_ALL, CARDS_AND_DEBT, PAY_DOWN_CARDS])
    for order in itertools.permutations(range(4)):
        shuffled = four[list(order)]
        assert [order[i] for i in pick(shuffled)] == [0, 1, 3]


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_shortlist_matches_the_rule_applied_one_option_at_a_time(k):
    rng = np.random.default_rng(k)
    sizes = np.array([0, 0, 1, 2, 4, 5, 8, 10])  # few values, so ties and exact 20% savings come up often
    cards_shown = set()
    for round_number in range(300):
        change = rng.choice(sizes, size=(rng.integers(1, 40), 3)) * np.array([0.01, 10.0, 10.0])
        change = change[(change > 0).any(axis=1)]  # the applicant unchanged is never an option
        if round_number % 2:
            distance, effort = change @ np.array([100, 0.1, 0.1]), change @ np.array([100, 0.2, 0.3])
        else:
            distance, effort = rng.integers(1, 6, len(change)) / 2, rng.integers(1, 6, len(change)) / 4
        expected = shortlist_the_slow_way(change, distance, effort, k)
        assert shortlist(change, distance, effort, k) == expected
        cards_shown.add(len(expected))
    assert cards_shown >= set(range(1, min(k, 3) + 1))


# ---------------------------------------------------------------------------
# card_names: what each suggestion shown is called
# ---------------------------------------------------------------------------

CLOSEST, EASIEST = {"Closest", "Closest and easiest"}, {"Easiest", "Closest and easiest"}


def names(cards: list) -> list:
    """card_names() for suggestions written as (distance, effort)."""
    table = np.array(cards, dtype=float).reshape(-1, 2)
    return card_names(table[:, 0], table[:, 1])


def test_the_closest_and_the_easiest_are_named_and_the_rest_are_another_way():
    assert names([(1.73, 2.00), (2.12, 0.89), (2.52, 0.39)]) == ["Closest", "Another way", "Easiest"]
    assert names([(1.73, 2.00), (2.52, 0.39)]) == ["Closest", "Easiest"]
    assert names([(1.2, 0.9), (1.5, 0.7), (1.8, 0.2), (2.4, 0.5)]) == ["Closest", "Another way", "Easiest", "Another way"]


def test_one_suggestion_can_be_named_both():
    assert names([(1.0, 0.1), (2.0, 0.5), (3.0, 0.9)]) == ["Closest and easiest", "Another way", "Another way"]
    assert names([(1.5, 0.23)]) == ["Closest and easiest"]
    assert names([]) == []


def test_the_names_stay_with_the_suggestions_whatever_order_they_are_in():
    """The app can sort the suggestions by effort. Each one keeps its name."""
    cards, called = [(1.73, 2.00), (2.12, 0.89), (2.52, 0.39)], ["Closest", "Another way", "Easiest"]
    for order in itertools.permutations(range(3)):
        assert names([cards[i] for i in order]) == [called[i] for i in order]


def test_names_break_ties_the_way_the_shortlist_does():
    # equally close: the easier one is the closest. Equally easy: the closer one is the easiest
    assert names([(1.0, 0.5), (1.0, 0.3), (2.0, 0.1)]) == ["Another way", "Closest", "Easiest"]
    assert names([(1.0, 0.9), (2.0, 0.2), (3.0, 0.2)]) == ["Closest", "Easiest", "Another way"]
    assert names([(1.0, 0.9), (3.0, 0.2), (2.0, 0.2)]) == ["Closest", "Another way", "Easiest"]


def test_rounding_noise_does_not_split_the_closest_from_the_easiest():
    assert names([(1.0, 0.3 + 1e-12), (2.0, 0.3)]) == ["Closest and easiest", "Another way"]
    assert names([(1.0 + 1e-12, 0.3), (1.0, 0.5)]) == ["Closest and easiest", "Another way"]
    assert names([(1.0, 0.9), (2.0, 0.2 + 1e-12), (3.0, 0.2)]) == ["Closest", "Easiest", "Another way"]
    assert names([(1.0, 0.3 + 1e-6), (2.0, 0.3)]) == ["Closest", "Easiest"]  # a real difference still counts


@pytest.mark.parametrize("k", [2, 3, 5])
def test_the_names_are_true_of_every_option_the_shortlist_chose_from(k):
    rng = np.random.default_rng(k)
    sizes = np.array([0, 0, 1, 2, 4, 5, 8, 10])  # few values, so ties come up often
    seen = set()
    for round_number in range(300):
        change = rng.choice(sizes, size=(rng.integers(1, 40), 3)) * np.array([0.01, 10.0, 10.0])
        change = change[(change > 0).any(axis=1)]
        if round_number % 2:
            distance, effort = change @ np.array([100, 0.1, 0.1]), change @ np.array([100, 0.2, 0.3])
        else:
            distance, effort = rng.integers(1, 6, len(change)) / 2, rng.integers(1, 6, len(change)) / 4
        keep = shortlist(change, distance, effort, k)
        called = card_names(distance[keep], effort[keep])
        seen.update(called)
        assert len(called) == len(keep)
        if not keep:
            continue
        closest = [i for i, name in zip(keep, called) if name in CLOSEST]
        easiest = [i for i, name in zip(keep, called) if name in EASIEST]
        assert len(closest) == len(easiest) == 1
        assert distance[closest[0]] <= distance.min() + 1e-9 and effort[easiest[0]] <= effort.min() + 1e-9
        # one suggestion is named both exactly when the shortlist's first pick is also the easiest option
        first_pick = shortlist(change, distance, effort, 1)[0]
        assert (closest == easiest) == (effort[first_pick] <= effort.min() + 1e-9)
        assert all(name == "Another way" for i, name in zip(keep, called) if i not in closest + easiest)
    assert seen == {"Closest", "Easiest", "Closest and easiest", "Another way"}


# ---------------------------------------------------------------------------
# Sharpening, with stand-in models whose edge of approval is known exactly
# ---------------------------------------------------------------------------

def test_a_one_feature_option_is_sharp_to_the_rounding_step(meta):
    """Approved at 50% utilization or less. The ladder steps from 51% to 49%, so the grid
    alone would ask for one point too many."""
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    assert 0.5 not in ladders(applicant.iloc[0])["revolving_utilization"]
    model = ApprovesWhen(lambda X: X["revolving_utilization"] <= 0.5)
    result = suggest(model, CUTOFF, meta, None, applicant)
    assert result[CHANGEABLE].to_numpy().tolist() == [[0.5, 1900, 4200]]


def test_a_two_feature_option_is_sharp_on_both_features(meta):
    """Approved with utilization at 61% or less and debt payments at $1,500 or less. Neither
    value is on a ladder and nothing less than both will do."""
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    values = ladders(applicant.iloc[0])
    assert 0.61 not in values["revolving_utilization"] and 1500 not in values["monthly_debt"]
    model = ApprovesWhen(lambda X: (X["revolving_utilization"] <= 0.61) & (X["monthly_debt"] <= 1500))
    result = suggest(model, CUTOFF, meta, None, applicant)
    assert result[CHANGEABLE].to_numpy().tolist() == [[0.61, 1500, 4200]]


def test_sharpening_is_good_to_a_tenth_of_a_ladder_step_when_the_range_is_wide(meta):
    """With $60,000 a month the income ladder moves $600 a step. Sharpening splits a step
    into FINE_STEPS, so it lands within $60 of the true edge and not on the nearest $10."""
    applicant = to_frame({**EXAMPLES["Maxed out cards"], "monthly_income": 60_000})
    assert ladders(applicant.iloc[0])["monthly_income"][:3].tolist() == [60_000, 60_600, 61_200]
    model = ApprovesWhen(lambda X: X["monthly_income"] >= 61_000)
    result = suggest(model, CUTOFF, meta, None, applicant)
    assert len(result) == 1
    assert 61_000 <= result.loc[0, "monthly_income"] <= 61_000 + 600 / FINE_STEPS


def test_a_grid_point_stays_put_when_nothing_closer_clears_the_bar(meta):
    applicant = to_frame({**EXAMPLES["Maxed out cards"], "monthly_income": 60_000})
    model = ApprovesWhen(lambda X: X["monthly_income"] >= 61_200)  # exactly a ladder value
    result = suggest(model, CUTOFF, meta, None, applicant)
    assert result[CHANGEABLE].to_numpy().tolist() == [[0.95, 1900, 61_200]]


# ---------------------------------------------------------------------------
# The bar, shared with the best case check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("risk, clears", [
    (0.0, True),
    (BAR - 1e-9, True),                   # just under the bar
    (BAR, False),                         # on the bar is not under it
    (CUTOFF - SAFETY_MARGIN / 2, False),  # below the cutoff but inside the safety margin
    (CUTOFF, False),
    (1.0, False),
], ids=["zero risk", "just under the bar", "on the bar", "inside the safety margin", "on the cutoff", "certain default"])
def test_the_bar_is_the_cutoff_minus_the_safety_margin(risk, clears):
    assert clears_bar(np.array([risk]), CUTOFF).tolist() == [clears]


def test_the_bar_does_not_depend_on_how_the_cutoff_is_stored():
    """XGBoost reports risk in 32 bit numbers. NumPy compares those differently against a
    Python number and a NumPy number, which could flip a risk sitting right on the bar."""
    on_the_bar = np.array([BAR], dtype=np.float32)
    assert clears_bar(on_the_bar, CUTOFF).tolist() == [False]
    assert clears_bar(on_the_bar, np.float64(CUTOFF)).tolist() == [False]


@pytest.mark.parametrize("risk_at_best_case, option_exists", [(BAR - 1e-9, True), (BAR, False)],
                         ids=["just under the bar", "on the bar"])
def test_both_searches_and_the_best_case_check_draw_the_line_in_the_same_place(risk_at_best_case, option_exists, meta):
    """Only the best case gets a risk below 1 here, so everything hangs on which side of the bar it lands."""
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    best = best_case(applicant)
    at_best_case = lambda X: np.all([np.isclose(X[feature], best[feature].iloc[0]) for feature in CHANGEABLE], axis=0)
    model = ApprovesWhen(at_best_case, risk=risk_at_best_case)
    assert best_case_fails(model, CUTOFF, applicant).tolist() == [not option_exists]
    from_the_grid = suggest(model, CUTOFF, meta, None, applicant)
    from_the_random_search = recourse.refine(model, CUTOFF, meta, applicant, best)
    assert len(from_the_grid) == len(from_the_random_search) == int(option_exists)
    if option_exists:
        assert from_the_grid[CHANGEABLE].to_numpy().tolist() == best[CHANGEABLE].to_numpy().tolist()


# ---------------------------------------------------------------------------
# lowest_risk: under the cutoff is not the same as clearing the bar
# ---------------------------------------------------------------------------

@ALL_MODELS
def test_lowest_risk_is_the_lowest_of_the_points_the_search_judges(name, models, meta, crowd):
    """The best case for the model with rules and the whole grid for the others. Whether an
    option exists is whether that lowest risk clears the bar."""
    model, cutoff = models[name], meta["thresholds"][name]
    declined = crowd[p_default(model, crowd) >= cutoff].head(30)
    has_an_option = set()
    for applicant in one_by_one(declined):
        judged = best_case(applicant) if name == RULES_MODEL else grid(applicant, 11)
        lowest = p_default(model, judged).min()
        assert lowest_risk(model, applicant, steps=11) == float(lowest)
        exists = len(options(model, cutoff, meta, applicant, steps=11)) > 0
        assert bool(clears_bar(lowest, cutoff)) == exists
        has_an_option.add(exists)
    assert has_an_option == {True, False}


def test_under_the_rules_nothing_on_the_grid_is_lower_than_the_best_case(models, crowd):
    model = models[RULES_MODEL]
    for applicant in one_by_one(crowd.head(40)):
        assert lowest_risk(model, applicant) == float(p_default(model, grid(applicant, 11)).min())


def test_without_the_rules_the_lowest_risk_can_sit_short_of_the_best_case(models):
    """Plain XGBoost scores this applicant lower with cards and debt paid off and no raise."""
    model, applicant = models["gradient_boosting"], to_frame(RAISE_HURTS)
    at_best_case = float(p_default(model, best_case(applicant))[0])
    assert lowest_risk(model, applicant) < at_best_case - 0.05
    assert lowest_risk(model, applicant, steps=2) == pytest.approx(min(p_default(model, grid(applicant, 2))))


@pytest.mark.parametrize("name, almost", [(RULES_MODEL, ALMOST_UNDER_RULES), ("gradient_boosting", ALMOST_UNDER_PLAIN)])
def test_an_applicant_can_get_under_the_cutoff_and_still_have_no_suggestion(name, almost, models, meta):
    """The lowest risk in reach is under the cutoff but not by the safety margin."""
    model, cutoff, applicant = models[name], meta["thresholds"][name], to_frame(almost)
    assert p_default(model, applicant)[0] >= cutoff
    assert cutoff - SAFETY_MARGIN <= lowest_risk(model, applicant) < cutoff
    assert suggest(model, cutoff, meta, None, applicant).empty


def test_with_no_way_out_the_lowest_risk_is_still_over_the_cutoff(models, meta):
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    assert lowest_risk(model, to_frame(NO_WAY_OUT)) >= cutoff


# ---------------------------------------------------------------------------
# The promises every suggestion keeps, for every model
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def suggestions(models, meta, declined):
    return {name: suggest(models[name], meta["thresholds"][name], meta, None, declined) for name in MODEL_NAMES}


@pytest.fixture(scope="module")
def from_the_random_search(models, meta, explainers, declined):
    return {name: recourse.suggest(models[name], meta["thresholds"][name], meta, explainers[name], declined)
            for name in MODEL_NAMES}


@ALL_MODELS
def test_the_example_is_declined_and_gets_suggestions(name, models, meta, declined, suggestions):
    assert p_default(models[name], declined)[0] >= meta["thresholds"][name]
    assert 1 <= len(suggestions[name]) <= 3


@ALL_MODELS
def test_every_suggestion_clears_the_bar(name, models, meta, suggestions):
    assert clears_bar(p_default(models[name], suggestions[name]), meta["thresholds"][name]).all()
    assert suggestions[name]["valid"].all()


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
    assert (after[CHANGEABLE] >= 0).all().all()
    assert (after["features_changed"] >= 1).all()


@ALL_MODELS
def test_every_suggested_value_is_rounded(name, declined, suggestions):
    before = declined.iloc[0]
    for feature, direction in ACTIONABLE.items():
        after = suggestions[name][feature]
        far_end = 0 if direction == "down" else before[feature] * (1 + MAX_INCREASE)
        in_steps = after / ROUND_TO[feature]
        on_a_step = np.isclose(in_steps, np.round(in_steps), atol=1e-6)
        assert (on_a_step | (after == before[feature]) | (after == far_end)).all(), feature


@ALL_MODELS
def test_suggestions_are_different_from_each_other_and_closest_first(name, suggestions):
    assert not suggestions[name][CHANGEABLE].duplicated().any()
    assert suggestions[name]["distance"].is_monotonic_increasing


@ALL_MODELS
def test_same_input_gives_the_same_suggestions(name, models, meta, explainers, declined, suggestions):
    """Nothing in a grid is random, so the explainer and the seed make no difference."""
    again = suggest(models[name], meta["thresholds"][name], meta, explainers[name], declined, seed=7)
    pd.testing.assert_frame_equal(again, suggestions[name])


@ALL_MODELS
def test_k_sets_how_many_suggestions_come_back(name, models, meta, declined, suggestions):
    only_one = suggest(models[name], meta["thresholds"][name], meta, None, declined, k=1)
    pd.testing.assert_frame_equal(only_one, suggestions[name].head(1))


@ALL_MODELS
def test_two_suggestions_are_the_closest_and_the_easiest_option(name, models, meta, declined):
    model, cutoff = models[name], meta["thresholds"][name]
    everything = recourse.score(model, cutoff, meta, declined.iloc[0], options(model, cutoff, meta, declined))
    two = suggest(model, cutoff, meta, None, declined, k=2)
    assert 1 <= len(two) <= 2
    assert two["distance"].min() == everything["distance"].min()
    assert two["effort"].min() == everything["effort"].min()


def test_the_app_example_gets_the_closest_the_easiest_and_one_more(models, meta, declined):
    """Cards 95%, debt payments $1,900, income $4,200. Under plain XGBoost paying cards down
    to 58% is the easiest of the 15 options the grid finds and the farthest, so the three
    closest never included it. Under the model with rules the option between the other two
    is the simpler of two versions that are $20 of debt and a $30 raise apart."""
    plain = suggest(models["gradient_boosting"], meta["thresholds"]["gradient_boosting"], meta, None, declined)
    rules = suggest(models[RULES_MODEL], meta["thresholds"][RULES_MODEL], meta, None, declined)
    assert CHANGEABLE == ["revolving_utilization", "monthly_debt", "monthly_income"]
    assert np.allclose(plain[CHANGEABLE], [[0.95, 0, 4200], [0.72, 1710, 4830], [0.58, 1900, 4200]])
    assert np.allclose(rules[CHANGEABLE], [[0.91, 1900, 5670], [0.78, 1730, 4200], [0.73, 1900, 4200]])
    assert plain["effort"].idxmin() == rules["effort"].idxmin() == 2  # last by distance, first by effort
    for shown in (plain, rules):
        assert card_names(shown["distance"], shown["effort"]) == ["Closest", "Another way", "Easiest"]
    simple = suggest(models["logistic_regression"], meta["thresholds"]["logistic_regression"], meta, None, declined)
    assert card_names(simple["distance"], simple["effort"]) == ["Closest and easiest"]


@ALL_MODELS
def test_the_names_are_true_of_everything_the_search_found(name, models, meta, crowd):
    model, cutoff = models[name], meta["thresholds"][name]
    declined = crowd[p_default(model, crowd) >= cutoff].head(30)
    seen = set()
    for applicant in one_by_one(declined):
        everything = recourse.score(model, cutoff, meta, applicant.iloc[0], options(model, cutoff, meta, applicant, steps=11))
        shown = suggest(model, cutoff, meta, None, applicant, steps=11)
        called = card_names(shown["distance"], shown["effort"])
        seen.update(called)
        assert len(called) == len(shown)
        if shown.empty:
            continue
        assert sum(what in CLOSEST for what in called) == sum(what in EASIEST for what in called) == 1
        for (_, card), what in zip(shown.iterrows(), called):
            assert what not in CLOSEST or card["distance"] == everything["distance"].min()
            assert what not in EASIEST or card["effort"] == everything["effort"].min()
    assert seen >= ({"Closest and easiest"} if name == "logistic_regression" else CLOSEST | EASIEST | {"Another way"})


@ALL_MODELS
def test_suggest_shows_what_shortlist_picks_out_of_every_option(name, models, meta, crowd):
    model, cutoff = models[name], meta["thresholds"][name]
    declined = crowd[p_default(model, crowd) >= cutoff].head(30)
    how_many = set()
    for applicant in one_by_one(declined):
        x = applicant.iloc[0]
        everything = recourse.score(model, cutoff, meta, x, options(model, cutoff, meta, applicant, steps=11))
        shown = suggest(model, cutoff, meta, None, applicant, steps=11)
        change = (everything[CHANGEABLE] - x[CHANGEABLE]).abs().to_numpy()
        distance, effort = everything["distance"].to_numpy(), everything["effort"].to_numpy()
        keep = shortlist(change, distance, effort, 3)
        pd.testing.assert_frame_equal(shown, everything.iloc[keep].reset_index(drop=True))
        how_many.add(len(shown))
        if everything.empty:
            continue
        assert keep == sorted(keep) and len(set(keep)) == len(keep) <= 3
        assert distance[keep].min() == distance.min() and effort[keep].min() == effort.min()
        # every suggestion but the closest and the easiest is different advice from all the others shown
        longer, moved = extra_steps(change[keep]), change[keep] > 1e-9
        for i in np.flatnonzero((distance[keep] > distance.min()) & (effort[keep] > effort.min())):
            for j in set(range(len(keep))) - {i}:
                assert not (moved[i] == moved[j]).all() and not longer[i, j] and not longer[j, i]
    # logistic regression rarely has more than one piece of advice to give
    assert how_many >= ({1} if name == "logistic_regression" else {1, 2, 3})


@ALL_MODELS
def test_it_can_stand_in_for_the_random_search(name, suggestions, from_the_random_search):
    """Same columns, so the app can call either one."""
    assert list(suggestions[name].columns) == list(from_the_random_search[name].columns)


@ALL_MODELS
def test_on_the_app_example_its_closest_option_is_at_least_as_close(name, suggestions, from_the_random_search):
    assert suggestions[name]["distance"].min() <= from_the_random_search[name]["distance"].min() + 1e-9


# ---------------------------------------------------------------------------
# Everything the search found, before it is cut down to a few suggestions
# ---------------------------------------------------------------------------

@ALL_MODELS
def test_options_are_checked_sorted_and_miss_no_approved_grid_point(name, models, meta, declined):
    model, cutoff, x = models[name], meta["thresholds"][name], declined.iloc[0]
    found = options(model, cutoff, meta, declined, steps=9)
    change = (found[CHANGEABLE] - x[CHANGEABLE]).abs().to_numpy()
    assert clears_bar(p_default(model, found), cutoff).all()
    assert not found[CHANGEABLE].duplicated().any()
    assert (change > 1e-9).any(axis=1).all()  # the applicant unchanged is not an option
    distance = (change / np.array([meta["mad"][feature] for feature in CHANGEABLE])).sum(axis=1)
    assert (np.diff(distance) >= -1e-12).all()

    # No approved grid point asks for less than all of the options do: each is matched or beaten by one
    points = grid(declined, steps=9)
    approved = points[clears_bar(p_default(model, points), cutoff)]
    asked = (approved[CHANGEABLE] - x[CHANGEABLE]).abs().to_numpy()
    matched_or_beaten = (change[None, :, :] <= asked[:, None, :] + 1e-9).all(axis=2).any(axis=1)
    assert len(approved) > 0 and matched_or_beaten.all()

    # and the first suggestion is the closest option
    first = suggest(model, cutoff, meta, None, declined, steps=9)
    assert first.loc[0, CHANGEABLE].tolist() == found.loc[0, CHANGEABLE].tolist()


# ---------------------------------------------------------------------------
# Exhaustive: what a random sample cannot promise
# ---------------------------------------------------------------------------

def test_finds_the_only_point_that_is_approved(meta):
    """One point in the middle of the grid, out of more than 130,000. A random sample has
    next to no chance of landing on it."""
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    points = grid(applicant)
    target = points.iloc[len(points) // 2 + 1234]
    assert (target[CHANGEABLE] != applicant.iloc[0][CHANGEABLE]).all()  # all three features have moved
    result = suggest(ApprovesOnly(**target[CHANGEABLE]), CUTOFF, meta, None, applicant)
    assert result[CHANGEABLE].to_numpy().tolist() == [target[CHANGEABLE].tolist()]


def test_a_failing_best_case_does_not_stop_the_search_for_plain_xgboost(models, meta):
    """Plain XGBoost declines this applicant's best case, yet paying off cards and debt with
    no raise is approved. The search has to look at every point to find that."""
    model, cutoff = models["gradient_boosting"], meta["thresholds"]["gradient_boosting"]
    applicant = to_frame(RAISE_HURTS)
    assert best_case_fails(model, cutoff, applicant).tolist() == [True]
    result = suggest(model, cutoff, meta, None, applicant)
    assert len(result) >= 1
    assert clears_bar(p_default(model, result), cutoff).all()


def test_plain_xgboost_gets_the_whole_grid_even_when_the_best_case_fails(models, meta):
    name = "gradient_boosting"
    applicant = to_frame(EXAMPLES["History of late payments"])
    assert best_case_fails(models[name], meta["thresholds"][name], applicant).tolist() == [True]
    counted = CountsRows(models[name])
    result = suggest(counted, meta["thresholds"][name], meta, None, applicant)
    assert counted.rows == len(grid(applicant))
    # Not a proof this time. No point on the grid clears the bar, which is all a grid can
    # say about a model without the rules.
    assert result.empty


# ---------------------------------------------------------------------------
# The model with monotonic rules: the search and the proof agree
# ---------------------------------------------------------------------------

def test_only_the_rules_model_is_treated_as_obeying_the_rules(models):
    assert [name for name in MODEL_NAMES if obeys_rules(models[name])] == [RULES_MODEL]
    assert not obeys_rules(FixedRisk(0.1))


def test_a_failing_best_case_ends_the_search_after_one_prediction(models, meta):
    counted = CountsRows(models[RULES_MODEL])
    result = suggest(counted, meta["thresholds"][RULES_MODEL], meta, None, to_frame(NO_WAY_OUT))
    assert counted.rows == 1
    assert result.empty
    assert list(result.columns) == list(suggest(models[RULES_MODEL], meta["thresholds"][RULES_MODEL], meta, None,
                                                to_frame(EXAMPLES["Maxed out cards"])).columns)


def test_an_option_exists_exactly_when_the_best_case_clears_the_bar(models, meta, crowd):
    """For the rules model this holds at any resolution, even a grid of three values per
    feature, because the grid always contains the best case."""
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    declined = crowd[p_default(model, crowd) >= cutoff]
    fails = best_case_fails(model, cutoff, declined)
    no_way_out, a_way_out = declined[fails].head(20), declined[~fails].head(20)
    assert len(no_way_out) == len(a_way_out) == 20
    for applicant in one_by_one(no_way_out):
        assert options(model, cutoff, meta, applicant, steps=3).empty
    for applicant in one_by_one(a_way_out):
        assert not options(model, cutoff, meta, applicant, steps=3).empty


def test_the_grid_alone_finds_nothing_where_the_proof_says_nothing_exists(models, meta, crowd):
    """The search skips the grid when the best case fails. Scoring the grid anyway shows the
    shortcut loses nothing."""
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    declined = crowd[p_default(model, crowd) >= cutoff]
    no_way_out = declined[best_case_fails(model, cutoff, declined)].head(10)
    assert len(no_way_out) == 10
    for applicant in one_by_one(no_way_out):
        assert not clears_bar(p_default(model, grid(applicant, steps=21)), cutoff).any()


def test_the_last_grid_point_gets_exactly_the_risk_of_the_best_case(models, several):
    """The proof reads one prediction and the grid reads many. For the far corner they have
    to be the same number, bit for bit."""
    model = models[RULES_MODEL]
    for applicant in one_by_one(several):
        assert p_default(model, grid(applicant, steps=11))[-1] == p_default(model, best_case(applicant))[0]
