"""The audit of the published numbers against the exhaustive search.

The audit itself needs the Kaggle data, so it cannot run here. What these tests pin down is
everything it is built from: the same applicants and cutoffs as the published runs, what
it reads from the saved random search, what it records about the grid search and the
arithmetic in every table. The last tests run the whole script on made up applicants.
"""
import sys

import numpy as np
import pandas as pd
import pytest

from helpers import ODD_NUMBERS, RULES_MODEL, ApprovesWhen, made_up_applicants
from src import recourse, search_audit
from src.best_case import best_case_fails
from src.config import ACTIONABLE, BASE_MODELS, MODEL_NAMES, ROUND_TO, SEED, TARGET
from src.examples import EXAMPLES, to_frame
from src.recourse import p_default, score
from src.search import ladders, options
from src.search_audit import (
    BETWEEN, COMPARISONS, ON_GRID, PLAIN, RULES, UNROUNDED, audit, best_case_table, closest_table, coverage_table,
    covered_at, cutoffs, gain_interval, gain_table, grid_search, history_table, markdown, missed_table,
    newly_covered_table, proof_table, random_search, ranking_table, report, resolution_table, sampled,
    saved_suggestions, why_closer,
)

CUTOFF = 0.2
MAXED_OUT = to_frame(EXAMPLES["Maxed out cards"])  # 95% utilization, $4,200 income, $1,900 debt payments


def rejected(model, cutoff: float, n: int, seed: int = 0) -> pd.DataFrame:
    """The first n of 300 made up applicants that a model rejects."""
    crowd = made_up_applicants(300, seed)
    return crowd[p_default(model, crowd) >= cutoff].head(n)


# ---------------------------------------------------------------------------
# The same applicants and cutoffs as the published runs
# ---------------------------------------------------------------------------

def test_the_comparisons_are_the_three_published_runs():
    assert RULES == RULES_MODEL
    assert list(COMPARISONS.values()) == [
        (BASE_MODELS, "", False),
        ([PLAIN, RULES], "monotone", False),
        ([PLAIN, RULES], "monotone_matched", True),
    ]


def test_every_model_keeps_its_own_cutoff_unless_approval_rates_are_matched(models, meta, crowd):
    assert cutoffs(models, meta, crowd, same_approval_rate=False) == meta["thresholds"]


def test_matching_gives_the_second_model_the_approval_rate_of_the_first(models, meta):
    val = made_up_applicants(2000, seed=3)
    pair = {name: models[name] for name in (PLAIN, RULES)}
    matched = cutoffs(pair, meta, val, same_approval_rate=True)
    assert matched[PLAIN] == meta["thresholds"][PLAIN]
    assert matched[RULES] != meta["thresholds"][RULES]
    assert type(matched[RULES]) is float  # a NumPy number here would move the bar by a rounding error
    approved = {name: (p_default(pair[name], val) < matched[name]).mean() for name in pair}
    assert abs(approved[PLAIN] - approved[RULES]) <= 1 / len(val)


def test_the_sample_is_drawn_from_applicants_every_model_rejects(models, meta, crowd):
    trio = {name: models[name] for name in BASE_MODELS}
    turned_down = [(p_default(model, crowd) >= meta["thresholds"][name]) for name, model in trio.items()]
    everyone_says_no = crowd[np.logical_and.reduce(turned_down)]
    count, sample = sampled(trio, meta["thresholds"], crowd, n=25)
    assert count == len(everyone_says_no) and 25 < count < len(crowd)
    assert len(sample) == 25 and sample.index.is_unique
    assert sample.index.isin(everyone_says_no.index).all()
    # the published runs drew their applicants with this line in recourse.main
    pd.testing.assert_frame_equal(sample, everyone_says_no.sample(25, random_state=SEED))


def test_the_sample_is_everyone_when_fewer_are_rejected_than_asked_for(models, meta, crowd):
    pair = {name: models[name] for name in (PLAIN, RULES)}
    count, sample = sampled(pair, meta["thresholds"], crowd, n=10_000)
    assert len(sample) == count
    assert sorted(sample.index) == sorted(sampled(pair, meta["thresholds"], crowd, n=count)[1].index)


# ---------------------------------------------------------------------------
# Reading what the random search saved
# ---------------------------------------------------------------------------

def saved(rows: list) -> pd.DataFrame:
    """A small suggestions file. Each row is (model, stage, applicant, valid, distance, utilization)."""
    frame = pd.DataFrame(rows, columns=["model", "stage", "applicant", "valid", "distance", "revolving_utilization"])
    return frame.assign(monthly_debt=1900.0, monthly_income=4200.0)


def test_random_search_keeps_the_closest_valid_refined_suggestion():
    suggestions = saved([
        (PLAIN, "dice_raw", 7, True, 0.5, 0.10),   # raw candidates are not suggestions
        (PLAIN, "refined", 7, True, 2.0, 0.60),
        (PLAIN, "refined", 7, True, 1.5, 0.70),    # the closest one for applicant 7
        (PLAIN, "refined", 7, False, 0.2, 0.90),   # does not flip the decision
        (RULES, "refined", 7, True, 0.1, 0.93),    # another model
        (PLAIN, "dice_raw", 8, True, 3.0, 0.20),   # applicant 8 has nothing refined
        (RULES, "refined", 9, True, 1.0, 0.50),    # applicant 9 only has a suggestion under the other model
    ])
    found = random_search(suggestions, PLAIN, pd.Index([9, 8, 7, 6]))
    assert list(found.index) == [9, 8, 7, 6]  # one row per sampled applicant, covered or not
    assert list(found["covered"]) == [False, False, True, False]
    assert found.loc[7, "distance"] == 1.5 and found.loc[7, "revolving_utilization"] == 0.70
    assert found.loc[[9, 8, 6], "distance"].isna().all()
    assert list(random_search(suggestions, RULES, pd.Index([9, 8, 7, 6]))["covered"]) == [True, False, True, False]


@pytest.fixture
def reports(tmp_path, monkeypatch):
    """An empty reports folder for the audit to read from and write to."""
    monkeypatch.setattr(search_audit, "REPORTS_DIR", tmp_path)
    return tmp_path


def test_a_saved_file_is_only_read_if_it_matches_the_rebuilt_sample(reports, crowd):
    sample, pair = crowd.iloc[[5, 3, 8]], {PLAIN: None, RULES: None}
    with pytest.raises(SystemExit, match="not found"):
        saved_suggestions("monotone", pair, sample)

    file = reports / "recourse_suggestions_monotone.csv"
    good = saved([(PLAIN, "refined", 5, True, 1.0, 0.5), (RULES, "refined", 8, True, 1.0, 0.5)])
    good.to_csv(file, index=False)
    pd.testing.assert_frame_equal(saved_suggestions("monotone", pair, sample), good)

    for rows in ([(PLAIN, "refined", 4, True, 1.0, 0.5)],                  # applicant 4 was never sampled
                 [("neural_network", "refined", 5, True, 1.0, 0.5)]):      # a model that is not in this comparison
        saved(rows).to_csv(file, index=False)
        with pytest.raises(SystemExit, match="does not match"):
            saved_suggestions("monotone", pair, sample)


def test_a_saved_list_of_applicants_has_to_be_the_rebuilt_sample_exactly(reports, crowd):
    sample, pair = crowd.iloc[[5, 3, 8]], {PLAIN: None}
    saved([(PLAIN, "refined", 5, True, 1.0, 0.5)]).to_csv(reports / "recourse_suggestions.csv", index=False)
    for applicants, matches in (([5, 3, 8], True), ([3, 5, 8], False), ([5, 3], False), ([5, 3, 8, 9], False)):
        pd.Series(applicants, name="applicant").to_csv(reports / "recourse_sample.csv", index=False)
        if matches:
            saved_suggestions("", pair, sample)
        else:
            with pytest.raises(SystemExit, match="does not match"):
                saved_suggestions("", pair, sample)


# ---------------------------------------------------------------------------
# What is recorded about the grid search
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(MODEL_NAMES))
def test_grid_search_reports_what_options_returns(models, meta, name):
    model, cutoff = models[name], meta["thresholds"][name]
    people = rejected(model, cutoff, 12, seed=6)
    seen = set()
    for i in range(len(people)):
        applicant = people.iloc[[i]]
        pool = score(model, cutoff, meta, applicant.iloc[0], options(model, cutoff, meta, applicant, steps=11))
        found = grid_search(model, cutoff, meta, applicant, steps=11)
        seen.add(found["grid_covered"])
        assert found["grid_covered"] == (not pool.empty) and found["options_found"] == len(pool)
        if found["grid_covered"]:
            assert found["grid_distance"] == pool["distance"].min()
            assert found["lowest_effort"] == pool["effort"].min()
        else:
            assert found == {"grid_covered": False, "options_found": 0}
    assert seen == {True, False}  # the made up applicants include both kinds


def test_grid_search_tells_the_easiest_option_from_the_closest(meta):
    """A raise to $5,460 is closer in distance. Paying cards down to 80% takes less effort."""
    either = ApprovesWhen(lambda X: (X["revolving_utilization"] <= 0.80) | (X["monthly_income"] >= 5460))
    found = grid_search(either, CUTOFF, meta, MAXED_OUT)
    assert found["options_found"] == 2
    assert found["grid_distance"] == pytest.approx((5460 - 4200) / meta["mad"]["monthly_income"])
    assert found["lowest_effort"] == pytest.approx((0.95 - 0.80) / 0.95)
    assert found["easiest_is_closest"] is False
    assert found["easiest_debt_cut"] == 0

    cards_only = ApprovesWhen(lambda X: X["revolving_utilization"] <= 0.80)
    found = grid_search(cards_only, CUTOFF, meta, MAXED_OUT)
    assert found["options_found"] == 1 and found["easiest_is_closest"] is True

    # Cutting debt payments to $1,400 is the closest option here. The easiest still leaves debt alone
    cards_or_debt = ApprovesWhen(lambda X: (X["revolving_utilization"] <= 0.80) | (X["monthly_debt"] <= 1400))
    found = grid_search(cards_or_debt, CUTOFF, meta, MAXED_OUT)
    assert found["grid_distance"] == pytest.approx((1900 - 1400) / meta["mad"]["monthly_debt"])
    assert found["easiest_is_closest"] is False and found["easiest_debt_cut"] == 0


def test_grid_search_records_how_much_debt_the_easiest_option_cuts(meta):
    nearly_all = ApprovesWhen(lambda X: X["monthly_debt"] <= 100)
    found = grid_search(nearly_all, CUTOFF, meta, MAXED_OUT)
    assert found["easiest_debt_cut"] == pytest.approx(1 - 100 / 1900)
    assert found["lowest_effort"] == pytest.approx(2 * (1 - 100 / 1900))  # debt payments carry a weight of 2

    no_debt = to_frame({**EXAMPLES["Maxed out cards"], "monthly_debt": 0})
    found = grid_search(ApprovesWhen(lambda X: X["revolving_utilization"] <= 0.80), CUTOFF, meta, no_debt)
    assert found["grid_covered"] and np.isnan(found["easiest_debt_cut"])  # nothing to cut a share of


@pytest.mark.parametrize("name", list(MODEL_NAMES))
def test_coverage_alone_agrees_with_the_full_search(models, meta, name):
    """The resolution check only asks whether any grid point clears the bar. That has to be
    the same answer as whether options() returns anything."""
    model, cutoff = models[name], meta["thresholds"][name]
    people = rejected(model, cutoff, 12, seed=4)
    for steps in (5, 11):
        full = [not options(model, cutoff, meta, people.iloc[[i]], steps).empty for i in range(len(people))]
        assert list(covered_at(model, cutoff, people, steps)) == full
        assert 0 < sum(full) < len(full)


def test_a_finer_grid_can_cover_more_applicants(models, meta):
    """Plain XGBoost approves some of these applicants only in a region that 5 values per
    feature step over and 11 do not."""
    model, cutoff = models[PLAIN], meta["thresholds"][PLAIN]
    people = rejected(model, cutoff, 12, seed=4)
    coarse, fine = covered_at(model, cutoff, people, 5), covered_at(model, cutoff, people, 11)
    assert 0 < coarse.sum() < fine.sum()
    random = found_by_random(people)
    assert list(audit(model, cutoff, meta, people, random, steps=5)["grid_covered"]) == list(coarse)
    assert list(audit(model, cutoff, meta, people, random, steps=11)["grid_covered"]) == list(fine)


def test_coverage_alone_is_held_to_the_same_bar_as_a_suggestion():
    """A risk under the cutoff is not enough. It has to be under the cutoff minus the safety margin."""
    def cards_paid_down(X):
        return X["revolving_utilization"] <= 0.80

    just_short = ApprovesWhen(cards_paid_down, risk=CUTOFF - 0.002)
    clear = ApprovesWhen(cards_paid_down, risk=CUTOFF - 0.006)
    assert list(covered_at(just_short, CUTOFF, MAXED_OUT, 11)) == [False]
    assert list(covered_at(clear, CUTOFF, MAXED_OUT, 11)) == [True]


# ---------------------------------------------------------------------------
# Why a suggestion from the random search can be closer than the grid's
# ---------------------------------------------------------------------------

def test_why_closer_tells_an_unrounded_value_from_one_the_grid_stepped_over():
    x = to_frame(ODD_NUMBERS).iloc[0]  # 95.37% utilization, $4,217.30 income, $1,903.37 debt payments
    tried = ladders(x)

    def suggestion(**changes):
        return pd.Series({**x[list(ACTIONABLE)].to_dict(), **changes})

    on_the_ladder = tried["monthly_debt"][2]
    skipped = on_the_ladder + ROUND_TO["monthly_debt"]  # a rounded value the ladder does not hold
    assert tried["monthly_debt"][1] > skipped > on_the_ladder

    assert why_closer(x, suggestion(monthly_debt=on_the_ladder)) == ON_GRID
    assert why_closer(x, suggestion(monthly_debt=skipped)) == BETWEEN
    assert why_closer(x, suggestion(monthly_debt=skipped + 3)) == UNROUNDED
    assert why_closer(x, suggestion(revolving_utilization=0.076)) == UNROUNDED
    # one odd value is enough, wherever it is
    assert why_closer(x, suggestion(monthly_debt=on_the_ladder, revolving_utilization=0.076)) == UNROUNDED
    on_the_other_ladder = tried["revolving_utilization"][5]
    assert why_closer(x, suggestion(monthly_debt=skipped, revolving_utilization=on_the_other_ladder)) == BETWEEN
    assert why_closer(x, suggestion(monthly_debt=on_the_ladder, monthly_income=tried["monthly_income"][3])) == ON_GRID
    # the applicant's own values are not on a rounding step. Left alone, they do not count
    assert why_closer(x, suggestion(revolving_utilization=on_the_other_ladder)) == ON_GRID


def test_the_far_end_of_a_range_counts_as_rounded():
    """Half as much income again is $6,325.95 here. It is not a multiple of $10 and it is
    still a value the grid tries and a suggestion can show."""
    x = to_frame(ODD_NUMBERS).iloc[0]
    most = pd.Series({**x[list(ACTIONABLE)].to_dict(), "monthly_income": x["monthly_income"] * 1.5})
    assert why_closer(x, most) == ON_GRID


def test_what_counts_as_on_the_grid_depends_on_the_resolution():
    x = MAXED_OUT.iloc[0]
    assert 0.63 in ladders(x, steps=4)["revolving_utilization"]  # a third of the way from 95% to 0
    assert not np.isclose(ladders(x)["revolving_utilization"], 0.63).any()
    option = pd.Series({**x[list(ACTIONABLE)].to_dict(), "revolving_utilization": 0.63})
    assert why_closer(x, option, steps=4) == ON_GRID
    assert why_closer(x, option) == BETWEEN


# ---------------------------------------------------------------------------
# One row per applicant
# ---------------------------------------------------------------------------

def found_by_random(sample: pd.DataFrame, **closest) -> pd.DataFrame:
    """What random_search would return if it had found, for the named applicants, a closest
    suggestion at (distance, utilization)."""
    rows = [(index, 1, True, *closest[key], 1900.0, 4200.0) if (key := f"applicant_{index}") in closest
            else (index, 0, False, np.nan, np.nan, np.nan, np.nan) for index in sample.index]
    columns = ["applicant", "rank", "covered", "distance", "revolving_utilization", "monthly_debt", "monthly_income"]
    return pd.DataFrame(rows, columns=columns).set_index("applicant").drop(columns="rank")


def test_audit_has_a_row_for_every_applicant_and_compares_the_two_searches(meta):
    """Four copies of one applicant. The stand-in model approves at 80% utilization or less,
    so the grid's closest option is 80%, at a distance of about 1.02."""
    cards_only = ApprovesWhen(lambda X: X["revolving_utilization"] <= 0.80)
    sample = pd.concat([MAXED_OUT] * 4)
    sample.index = [40, 10, 30, 20]
    grid_distance = (0.95 - 0.80) / meta["mad"]["revolving_utilization"]
    # applicant 10: the same suggestion, with a distance that differs by rounding error and nothing more
    random = found_by_random(sample, applicant_10=(grid_distance - 1e-12, 0.80), applicant_30=(0.9, 0.818),
                             applicant_20=(1.5, 0.73))
    out = audit(cards_only, CUTOFF, meta, sample, random)

    assert list(out.index) == [40, 10, 30, 20] and out.index.name == "applicant"
    assert out["grid_covered"].all() and np.allclose(out["grid_distance"], grid_distance)
    assert list(out["random_covered"]) == [False, True, True, True]
    assert np.isnan(out.loc[40, "random_distance"]) and out.loc[20, "random_distance"] == 1.5
    # only applicant 30 has a closer suggestion from the random search and it is unrounded
    assert list(out["random_closer_with"]) == ["", "", UNROUNDED, ""]
    assert not out["best_case_fails"].any() and not out["best_case_is_proof"].any()
    assert (out["late_90"] == 0).all()


def test_audit_agrees_with_the_proof_for_the_model_with_rules(models, meta, explainers):
    """Run both searches for real. Under the model with rules an applicant has a suggestion
    exactly when the best case clears the bar and the random search cannot find one for
    anybody the proof rules out."""
    model, cutoff = models[RULES], meta["thresholds"][RULES]
    sample = rejected(model, cutoff, 12, seed=6)
    parts = []
    for i, index in enumerate(sample.index):
        found = recourse.suggest(model, cutoff, meta, explainers[RULES], sample.loc[[index]], seed=SEED + i)
        parts.append(found.assign(model=RULES, stage="refined", applicant=index))
    out = audit(model, cutoff, meta, sample, random_search(pd.concat(parts), RULES, sample.index), steps=5)

    proven = best_case_fails(model, cutoff, sample)
    assert 0 < proven.sum() < len(sample)
    assert out["best_case_is_proof"].all() and (out["best_case_fails"] == proven).all()
    assert (out["grid_covered"] == ~proven).all()
    assert out["random_covered"].any() and not (out["random_covered"] & proven).any()
    assert (out.loc[~out["grid_covered"], "options_found"] == 0).all()
    assert proof_table(out.assign(comparison="Made up", model=RULES))["grid agrees with the proof"].item() == "yes"


def test_a_failing_best_case_is_only_a_proof_with_the_rules(models, meta):
    for name in MODEL_NAMES:
        model, cutoff = models[name], meta["thresholds"][name]
        sample = rejected(model, cutoff, 3)
        out = audit(model, cutoff, meta, sample, found_by_random(sample), steps=5)
        assert out["best_case_is_proof"].all() == (name == RULES)


# ---------------------------------------------------------------------------
# The tables. Six made up applicants under two models, with every number worked out by hand
# ---------------------------------------------------------------------------

COLUMNS = ["random_covered", "random_distance", "grid_covered", "options_found", "grid_distance", "lowest_effort",
           "easiest_is_closest", "easiest_debt_cut", "random_closer_with", "best_case_fails", "late_90"]
NOTHING = (False, np.nan, False, 0, np.nan, np.nan, np.nan, np.nan, "")
UNDER_PLAIN = {
    101: (True, 2.0, True, 3, 1.5, 0.30, False, 0.00, "", False, 0),         # the grid is closer
    102: (True, 1.0, True, 1, 1.0, 0.50, True, 0.00, "", True, 1),           # the same and its best case fails
    103: (True, 0.8, True, 2, 1.2, 0.40, True, 0.20, UNROUNDED, False, 0),   # the random search is closer by 0.4
    104: (False, np.nan, True, 4, 3.0, 2.50, False, 0.95, "", True, 2),      # only the grid finds one and it is hard
    105: (*NOTHING, True, 4),
    106: (*NOTHING, True, 3),
}
UNDER_RULES = {
    101: (True, 1.4, True, 5, 1.1, 0.20, True, 0.00, "", False, 0),
    102: (True, 0.9, True, 2, 0.9, 0.45, False, 0.10, "", False, 1),
    103: (True, 1.1, True, 3, 1.0, 0.35, True, 0.00, "", False, 0),
    104: (False, np.nan, True, 2, 2.0, 1.50, True, 0.90, "", False, 2),      # a cut of exactly 90% counts
    105: (False, np.nan, True, 1, 4.0, 3.00, True, 1.00, "", False, 4),      # only the rules give this one a way out
    106: (*NOTHING, True, 3),                                                # proven to have none
}


def made_up_results(comparison: str = "Rules, same approval rate", **by_model) -> pd.DataFrame:
    by_model = by_model or {PLAIN: UNDER_PLAIN, RULES: UNDER_RULES}
    parts = []
    for model, rows in by_model.items():
        part = pd.DataFrame.from_dict(rows, orient="index", columns=COLUMNS).rename_axis("applicant")
        parts.append(part.assign(best_case_is_proof=model == RULES, comparison=comparison, model=model,
                                 cutoff=0.2, rejected_by_all=1234))
    return pd.concat(parts)


def only_row(table: pd.DataFrame, model: str) -> dict:
    return table[table["model"] == MODEL_NAMES[model]].iloc[0].to_dict()


def test_coverage_is_out_of_everyone_sampled():
    table = coverage_table(made_up_results())
    assert list(table["model"]) == [MODEL_NAMES[PLAIN], MODEL_NAMES[RULES]]
    plain, rules = only_row(table, PLAIN), only_row(table, RULES)
    assert plain["random search"] == "3 (50.0%)" and plain["grid search"] == "4 (66.7%)"
    assert rules["random search"] == "3 (50.0%)" and rules["grid search"] == "5 (83.3%)"
    assert plain["found only by the grid"] == 1 and rules["found only by the grid"] == 2
    assert plain["found only by the random search"] == rules["found only by the random search"] == 0


def test_an_applicant_only_the_random_search_covers_is_counted():
    results = made_up_results(**{PLAIN: {**UNDER_PLAIN, 105: (True, 2.0, *NOTHING[2:], True, 4)}})
    row = only_row(coverage_table(results), PLAIN)
    assert row["random search"] == "4 (66.7%)" and row["grid search"] == "4 (66.7%)"
    assert row["found only by the random search"] == 1 and row["found only by the grid"] == 1


def test_best_case_table_counts_covered_applicants_whose_best_case_fails():
    table = best_case_table(made_up_results())
    assert list(only_row(table, PLAIN).values())[2:] == [4, 2, 1]
    assert list(only_row(table, RULES).values())[2:] == [1, 0, 0]


def test_proof_table_splits_everyone_into_three_groups():
    results = made_up_results()
    table = proof_table(results)
    assert list(table["model"]) == [MODEL_NAMES[RULES]]  # only the model the proof holds for
    row = table.iloc[0]
    groups = [row[column] for column in ("proven to have no suggestion", "found by the random search",
                                         "missed by the random search")]
    assert groups == [1, 3, 2] and sum(groups) == row["sampled"] == 6
    assert row["grid agrees with the proof"] == "yes"

    for applicant, covered in ((106, True), (105, False)):  # a suggestion the proof rules out, or one it does not
        broken = results.copy()
        broken.loc[(broken.index == applicant) & (broken["model"] == RULES), "grid_covered"] = covered
        assert proof_table(broken)["grid agrees with the proof"].item() == "no"


def test_closest_table_only_compares_applicants_both_searches_cover():
    row = only_row(closest_table(made_up_results()), PLAIN)
    assert row["both found one"] == 3
    assert (row["grid closer"], row["same"], row["random search closer"]) == (1, 1, 1)
    assert row["largest gap"] == "0.40"
    assert (row[f"with {UNROUNDED}"], row[f"with {BETWEEN}"], row[f"with {ON_GRID}"]) == (1, 0, 0)

    row = only_row(closest_table(made_up_results()), RULES)
    assert (row["grid closer"], row["same"], row["random search closer"]) == (2, 1, 0)
    assert row["largest gap"] == ""


def test_missed_table_splits_covered_applicants_by_whether_the_random_search_found_them():
    table = missed_table(made_up_results())
    plain = table[table["model"] == MODEL_NAMES[PLAIN]].set_index("found by")
    assert list(plain.loc["both searches"])[2:] == [3, "0.40", "0.0%"]
    assert list(plain.loc["only the grid"])[2:] == [1, "2.50", "100.0%"]
    rules = table[table["model"] == MODEL_NAMES[RULES]].set_index("found by")
    assert list(rules.loc["both searches"])[2:] == [3, "0.35", "0.0%"]
    assert list(rules.loc["only the grid"])[2:] == [2, "2.25", "100.0%"]


def test_a_group_with_nobody_in_it_is_left_blank():
    everyone_found = {index: (True, 1.0, *row[2:]) for index, row in UNDER_PLAIN.items() if row[2]}
    table = missed_table(made_up_results(**{PLAIN: everyone_found})).set_index("found by")
    assert list(table.loc["only the grid"])[2:] == [0, "", ""]
    history = history_table(made_up_results(**{PLAIN: everyone_found})).iloc[0]
    assert history["grid search: no suggestion"] == "" and history["grid search: a suggestion"] == "0.75"


def test_ranking_table_only_counts_applicants_with_a_choice():
    table = ranking_table(made_up_results())
    assert "All models" not in set(table["model"])  # a total is only given for the main comparison
    plain, rules = only_row(table, PLAIN), only_row(table, RULES)
    assert list(plain.values())[2:] == [3, 2, "66.7%"]  # applicants 101, 103 and 104 have two or more options
    assert list(rules.values())[2:] == [4, 1, "25.0%"]

    three = pd.concat([made_up_results("Main comparison", **{name: UNDER_PLAIN}) for name in BASE_MODELS])
    table = ranking_table(three)
    assert list(table["model"]) == [*(MODEL_NAMES[name] for name in BASE_MODELS), "All models"]
    assert list(table.iloc[-1])[2:] == [9, 6, "66.7%"]


def test_history_table_averages_late_payments_with_and_without_a_suggestion():
    row = only_row(history_table(made_up_results()), PLAIN)
    assert row["random search: no suggestion"] == "3.00" and row["random search: a suggestion"] == "0.33"
    assert row["grid search: no suggestion"] == "3.50" and row["grid search: a suggestion"] == "0.75"


def test_gain_table_gives_the_gain_in_points_and_an_interval_for_the_grid():
    table = gain_table(made_up_results()).set_index("search")
    assert list(table.loc["random"])[1:] == ["50.0%", "50.0%", "0.0", ""]
    low, high = (float(end) for end in table.loc["grid", "95% interval"].split(" to "))
    assert list(table.loc["grid"])[1:4] == ["66.7%", "83.3%", "16.7"]
    assert low <= 16.7 <= high
    # with six applicants, five of whom agree, a resample can only land on a few values
    assert low == 0.0 and high == 50.0

    assert gain_table(made_up_results("Main comparison", **{name: UNDER_PLAIN for name in BASE_MODELS})).empty


def test_newly_covered_table_describes_who_the_rules_add():
    table = newly_covered_table(made_up_results()).set_index("measure")["Rules, same approval rate"]
    assert (table["Covered by both"], table["Covered only with rules"], table["Covered only by plain"]) == (4, 1, 0)
    assert table["Median lowest effort: covered by both, plain"] == "0.45"
    assert table["Median lowest effort: covered by both, with rules"] == "0.40"
    assert table["Median lowest effort: covered only with rules"] == "3.00"
    assert table["Asked to cut debt payments 90%+: covered by both, with rules"] == "25.0%"
    assert table["Asked to cut debt payments 90%+: covered only with rules"] == "100.0%"


# ---------------------------------------------------------------------------
# The interval
# ---------------------------------------------------------------------------

def test_gain_interval_on_cases_with_a_known_answer():
    everyone, nobody = np.ones(200, dtype=bool), np.zeros(200, dtype=bool)
    assert gain_interval(everyone, everyone) == (0.0, 0.0)
    assert gain_interval(nobody, everyone) == (1.0, 1.0)
    assert gain_interval(everyone, nobody) == (-1.0, -1.0)


def test_gain_interval_brackets_the_gain_and_narrows_with_more_applicants():
    rng = np.random.default_rng(1)
    widths = []
    for n in (100, 400, 1600):
        plain, rules = rng.random(n) < 0.6, rng.random(n) < 0.8
        low, high = gain_interval(plain, rules)
        assert low < rules.mean() - plain.mean() < high
        assert (low, high) == gain_interval(plain, rules)  # the same answer every time it is run
        widths.append(high - low)
    assert widths[0] > widths[1] > widths[2]


def test_gain_interval_treats_the_two_models_alike():
    rng = np.random.default_rng(2)
    plain, rules = rng.random(300) < 0.5, rng.random(300) < 0.7
    low, high = gain_interval(plain, rules)
    assert gain_interval(rules, plain) == pytest.approx((-high, -low))


def test_gain_interval_matches_resampling_the_differences_directly():
    """Resampling applicants and taking the gap in coverage is the same as resampling each
    applicant's own difference, which is quick to write out in full."""
    rng = np.random.default_rng(3)
    plain, rules = rng.random(250) < 0.55, rng.random(250) < 0.75
    difference = rules.astype(int) - plain.astype(int)
    picks = np.random.default_rng(SEED).integers(0, 250, (search_audit.RESAMPLES, 250))
    expected = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
    assert gain_interval(plain, rules) == pytest.approx(tuple(expected))


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def test_markdown_writes_every_cell_as_it_was_given():
    table = markdown(pd.DataFrame({"model": ["a", "b"], "effort": ["0.60", "2.00"], "n": [5, 10], "gap": ["", "0.40"]}))
    lines = table.splitlines()
    assert [cell.strip() for cell in lines[2].split("|")[1:-1]] == ["a", "0.60", "5", ""]
    assert [cell.strip() for cell in lines[3].split("|")[1:-1]] == ["b", "2.00", "10", "0.40"]
    assert lines[1].split("|")[1:-1] == [":--------", "---------:", "----:", "------:"]  # numbers on the right


def test_the_report_holds_every_table_and_states_its_limits():
    results = pd.concat([made_up_results("Main comparison", **{name: UNDER_PLAIN for name in BASE_MODELS}),
                         made_up_results("Rules, own cutoffs"), made_up_results()])
    resolution = resolution_table([("Main comparison", PLAIN, 6, {11: 3, 51: 4})])
    assert list(resolution.iloc[0])[2:] == ["3 (50.0%)", "4 (66.7%)"]
    text = report(results, resolution, steps=51)

    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert headings == ["# Search audit", "## Coverage", "## Best case check", "## Closest suggestion",
                        "## How demanding the missed suggestions are", "## Effort against distance",
                        "## Payment history", "## Rules experiment", "## Resolution"]
    assert "nan" not in text.lower()
    assert "51 values per feature, so one step is 2.0% of the range" in text
    assert "a floor for the models without rules" in text
    assert " 1,234 |" in text and " 4 (66.7%) |" in text
    for name in MODEL_NAMES.values():
        assert name in text
    assert "one step is 10.0% of the range" in report(results, resolution, steps=11)


# ---------------------------------------------------------------------------
# The whole script, on made up applicants in place of the Kaggle data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def published_runs(tmp_path_factory):
    """Run src.recourse three times the way the published numbers were made, on 60 made up
    applicants with 4 sampled per comparison. Returns the reports folder and the applicants."""
    folder = tmp_path_factory.mktemp("reports")
    val, test = (made_up_applicants(60, seed).assign(**{TARGET: lambda frame: frame["late_90"] > 1}) for seed in (7, 8))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("src.data.prepare", lambda: (None, val, test, None, None))
        patch.setattr(recourse, "REPORTS_DIR", folder)
        for names, tag, same_approval_rate in COMPARISONS.values():
            arguments = ["--n", "4", "--models", *names]
            arguments += ["--tag", tag] if tag else []
            arguments += ["--same-approval-rate"] if same_approval_rate else []
            patch.setattr(sys, "argv", ["recourse", *arguments])
            recourse.main()
    return folder, val, test


@pytest.fixture
def audit_of_those_runs(published_runs, monkeypatch):
    """Point the audit at those runs, with a small grid so it is quick. Returns the reports folder."""
    folder, val, test = published_runs
    monkeypatch.setattr(search_audit, "prepare", lambda: (None, val, test, None, None))
    monkeypatch.setattr(search_audit, "REPORTS_DIR", folder)
    monkeypatch.setattr(search_audit, "SAMPLED", 4)
    monkeypatch.setattr(search_audit, "RESOLUTIONS", [3, 5])
    monkeypatch.setattr(sys, "argv", ["search_audit", "--steps", "5"])
    return folder


def test_the_audit_runs_end_to_end_on_the_files_the_published_runs_write(audit_of_those_runs, published_runs,
                                                                         models, meta, capsys):
    """The audit works out the cutoffs and draws the applicants itself. src.recourse saved
    its own list of applicants for each run and the audit stops unless the two lists are the
    same, so getting to the end shows they are."""
    reports, (_, val, test) = audit_of_those_runs, published_runs
    search_audit.main()
    assert "Wrote reports/search_audit_5_steps.md" in capsys.readouterr().out
    text = (reports / "search_audit_5_steps.md").read_text()
    results = pd.read_csv(reports / "search_audit_applicants_5_steps.csv")

    assert len(results) == 4 * 7 and (results.groupby(["comparison", "model"]).size() == 4).all()
    assert "5 values per feature, so one step is 25.0% of the range" in text
    assert " 3 values |" in text and " 5 values |" in text and "nan" not in text.lower()
    for (names, tag, same_approval_rate), (comparison, run) in zip(COMPARISONS.values(),
                                                                   results.groupby("comparison", sort=False)):
        suffix = f"_{tag}" if tag else ""
        cutoff = cutoffs({name: models[name] for name in names}, meta, val, same_approval_rate)
        drawn_by_recourse = list(pd.read_csv(reports / f"recourse_sample{suffix}.csv")["applicant"])
        saved_run = pd.read_csv(reports / f"recourse_suggestions{suffix}.csv")
        assert list(run["model"].unique()) == names
        for name, rows in run.groupby("model", sort=False):
            assert list(rows["applicant"]) == drawn_by_recourse
            assert (rows["cutoff"] == cutoff[name]).all()
            sample = test.loc[drawn_by_recourse].drop(columns=TARGET)
            pools = [options(models[name], cutoff[name], meta, sample.loc[[index]], steps=5) for index in sample.index]
            assert list(rows["options_found"]) == [len(pool) for pool in pools]  # the grid it was asked for
            if name != RULES:
                at = [f"{covered.sum()} ({covered.mean():.1%})" for covered in
                      (covered_at(models[name], cutoff[name], sample, steps) for steps in (3, 5))]
                assert f"| {comparison} | {MODEL_NAMES[name]} | {at[0]} | {at[1]} |" in " ".join(text.split())
            refined = saved_run[(saved_run["model"] == name) & (saved_run["stage"] == "refined") & saved_run["valid"]]
            assert set(rows.loc[rows["random_covered"], "applicant"]) == set(refined["applicant"])
            assert f"| {comparison} | {MODEL_NAMES[name]} |" in " ".join(text.split())
    with_rules = results[results["model"] == RULES]
    assert (with_rules["grid_covered"] == ~with_rules["best_case_fails"]).all()
    resolution = [line for line in text[text.index("## Resolution"):].splitlines() if line.startswith("|")][2:]
    assert len(resolution) == 5 and not any(MODEL_NAMES[RULES] in line for line in resolution)


def test_the_audit_stops_if_it_would_draw_other_applicants(audit_of_those_runs, monkeypatch):
    before = {file.name: file.stat().st_mtime_ns for file in audit_of_those_runs.iterdir()}
    monkeypatch.setattr(search_audit, "SEED", SEED + 1)
    with pytest.raises(SystemExit, match="does not match"):
        search_audit.main()
    assert {file.name: file.stat().st_mtime_ns for file in audit_of_those_runs.iterdir()} == before  # nothing written


def test_the_audit_needs_the_saved_runs(reports, monkeypatch):
    people = made_up_applicants(60, 7).assign(**{TARGET: 0})
    monkeypatch.setattr(search_audit, "prepare", lambda: (None, people, people, None, None))
    monkeypatch.setattr(sys, "argv", ["search_audit"])
    with pytest.raises(SystemExit, match="recourse_suggestions.csv not found"):
        search_audit.main()
