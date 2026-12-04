"""The report on what an applicant is shown out of everything the grid search finds.

The report itself needs the Kaggle data, so it cannot run here. What these tests pin down is
everything it is built from: the suggestions it counts are the ones search.suggest returns,
what it records about each applicant and the arithmetic in every table. The last tests run
the whole script on made up applicants.
"""
import sys

import numpy as np
import pandas as pd
import pytest

from helpers import CHANGEABLE, RULES_MODEL, ApprovesWhen, made_up_applicants
from src import search_summary
from src.best_case import clears_bar
from src.config import BASE_MODELS, MIN_SAVING, MODEL_NAMES, TARGET
from src.examples import EXAMPLES, to_frame
from src.recourse import p_default, score
from src.search import options, suggest
from src.search_audit import COMPARISONS, PLAIN, RULES, cutoffs, sampled
from src.search_summary import (
    SHOWN, closest_and_easiest_table, count_table, look, look_at_everyone, report, shown_table,
)

CUTOFF = 0.2
MAXED_OUT = to_frame(EXAMPLES["Maxed out cards"])  # 95% utilization, $1,900 debt payments, $4,200 income


def rejected(model, cutoff: float, n: int) -> pd.DataFrame:
    """The first n of 300 made up applicants that a model rejects."""
    crowd = made_up_applicants(300)
    return crowd[p_default(model, crowd) >= cutoff].head(n)


# ---------------------------------------------------------------------------
# One applicant
# ---------------------------------------------------------------------------

def test_as_many_suggestions_are_shown_as_in_the_app():
    assert SHOWN == 3


def test_look_at_an_applicant_whose_easiest_option_is_the_farthest(meta):
    """Four ways to be approved. Paying off all debt is the closest and the hardest. Paying
    cards down to 58% is the easiest and the farthest, so the three closest leave it out."""
    model = ApprovesWhen(lambda X: (X["monthly_debt"] <= 0) | (X["revolving_utilization"] <= 0.58)
                         | ((X["revolving_utilization"] <= 0.72) & (X["monthly_debt"] <= 1100))
                         | ((X["revolving_utilization"] <= 0.72) & (X["monthly_income"] >= 5490)))
    facts, cards = look(model, CUTOFF, meta, MAXED_OUT)
    assert facts == {"options_found": 4, "shown": 3, "one_feature_fix": True, "two_different": True,
                     "extra_steps": False, "missing_from_walk": True}
    assert np.allclose(cards[CHANGEABLE], [[0.95, 0, 4200], [0.72, 1100, 4200], [0.58, 1900, 4200]])
    assert cards["effort"].idxmin() == 2 and cards["clears_bar"].all()


def test_look_at_an_applicant_whose_closest_option_is_the_easiest_with_extra_steps(meta):
    """Cards down to 73%, or down to 75% with $40 more income. The second is closer and
    still asks for 20 of the 22 points, so it is the first with an extra step. Both are shown."""
    model = ApprovesWhen(lambda X: (X["revolving_utilization"] <= 0.73)
                         | ((X["revolving_utilization"] <= 0.75) & (X["monthly_income"] >= 4240)))
    facts, cards = look(model, CUTOFF, meta, MAXED_OUT)
    assert facts == {"options_found": 2, "shown": 2, "one_feature_fix": True, "two_different": True,
                     "extra_steps": True, "missing_from_walk": False}
    assert np.allclose(cards[CHANGEABLE], [[0.75, 1900, 4240], [0.73, 1900, 4200]])


def test_look_at_an_applicant_whose_easiest_option_is_the_closest_with_extra_steps(meta):
    """$2,000 more income, or $1,700 more with cards down to 90%. The second still asks for
    most of the raise, so it is the first with an extra step, yet the smaller raise makes
    it the easier of the two. The three closest that differ would stop at the first."""
    model = ApprovesWhen(lambda X: (X["monthly_income"] >= 6200)
                         | ((X["monthly_income"] >= 5900) & (X["revolving_utilization"] <= 0.90)))
    facts, cards = look(model, CUTOFF, meta, MAXED_OUT)
    assert facts == {"options_found": 2, "shown": 2, "one_feature_fix": True, "two_different": True,
                     "extra_steps": True, "missing_from_walk": True}
    assert np.allclose(cards[CHANGEABLE], [[0.95, 1900, 6200], [0.90, 1900, 5900]])
    assert cards["effort"].idxmin() == 1


def test_a_suggestion_that_fails_when_it_is_scored_again_is_counted_as_missing_the_bar(meta):
    """Stands in for a fault in the search. This model approves cards at 50% or less while
    it is asked about many rows at once and nobody when it is asked about one row, which is
    how the single option found gets its score."""
    model = ApprovesWhen(lambda X: (X["revolving_utilization"] <= 0.5) & (len(X) > 1))
    facts, cards = look(model, CUTOFF, meta, MAXED_OUT)
    assert facts["shown"] == 1 and cards["clears_bar"].tolist() == [False]


def test_look_at_an_applicant_with_one_option_and_one_with_none(meta):
    one_way = ApprovesWhen(lambda X: (X["revolving_utilization"] <= 0.5) & (X["monthly_debt"] <= 1500))
    facts, cards = look(one_way, CUTOFF, meta, MAXED_OUT)
    assert facts == {"options_found": 1, "shown": 1, "one_feature_fix": False, "two_different": False,
                     "extra_steps": False, "missing_from_walk": False}
    assert np.allclose(cards[CHANGEABLE], [[0.5, 1500, 4200]])

    no_way = ApprovesWhen(lambda X: X["revolving_utilization"] < 0)
    facts, cards = look(no_way, CUTOFF, meta, MAXED_OUT)
    assert facts == {"options_found": 0, "shown": 0, "one_feature_fix": False, "two_different": False,
                     "extra_steps": False, "missing_from_walk": False}
    assert cards.empty and "clears_bar" in cards


def walk_in_refine(change: np.ndarray, k: int) -> list:
    """The loop recourse.refine runs to keep the closest options that differ."""
    keep = []
    for i in range(len(change)):
        same_features = any(((change[i] > 1e-9) == (change[j] > 1e-9)).all() for j in keep)
        redundant = any(not (change[i] < (1 - MIN_SAVING) * change[j]).any() for j in keep)
        if not same_features and not redundant:
            keep.append(i)
        if len(keep) == k:
            break
    return keep


def is_extra_steps(longer: np.ndarray, shorter: np.ndarray) -> bool:
    changed_by_longer, changed_by_shorter = set(np.flatnonzero(longer > 1e-9)), set(np.flatnonzero(shorter > 1e-9))
    saves = any(longer[feature] <= (1 - MIN_SAVING) * shorter[feature] + 1e-9 for feature in changed_by_shorter)
    return changed_by_longer > changed_by_shorter and not saves


@pytest.mark.parametrize("name", list(MODEL_NAMES))
def test_look_records_what_suggest_shows_and_what_the_options_say(models, meta, name):
    """Every fact worked out again from search.options and search.suggest, the slow way."""
    model, cutoff = models[name], meta["thresholds"][name]
    seen = {fact: set() for fact in ("two_different", "extra_steps", "missing_from_walk", "one_feature_fix")}
    sample = rejected(model, cutoff, 40 if name == RULES_MODEL else 12)
    for index in sample.index:
        applicant = sample.loc[[index]]
        x = applicant.iloc[0]
        facts, cards = look(model, cutoff, meta, applicant, steps=11)
        shown = suggest(model, cutoff, meta, None, applicant, steps=11)
        pd.testing.assert_frame_equal(cards.drop(columns="clears_bar"), shown)
        if len(shown):
            assert cards["clears_bar"].tolist() == clears_bar(p_default(model, shown), cutoff).tolist()

        pool = score(model, cutoff, meta, x, options(model, cutoff, meta, applicant, steps=11))
        change = (pool[CHANGEABLE] - x[CHANGEABLE]).abs().to_numpy()
        assert facts["options_found"] == len(pool) and facts["shown"] == len(shown)
        moved_by_each = ((shown[CHANGEABLE] - x[CHANGEABLE]).abs() > 1e-9).sum(axis=1)
        assert facts["one_feature_fix"] == bool((moved_by_each == 1).any())
        if len(pool) < 2:
            assert not (facts["two_different"] or facts["extra_steps"] or facts["missing_from_walk"])
            continue
        closest, easiest = pool["distance"].idxmin(), pool["effort"].idxmin()
        as_close_as_any = pool["distance"] <= pool["distance"].min() + 1e-9
        as_easy_as_any = pool["effort"] <= pool["effort"].min() + 1e-9
        both = pool[as_close_as_any & as_easy_as_any]
        assert facts["two_different"] == both.empty
        assert facts["extra_steps"] == (both.empty and (is_extra_steps(change[closest], change[easiest])
                                                        or is_extra_steps(change[easiest], change[closest])))
        assert facts["missing_from_walk"] == (easiest not in walk_in_refine(change, 3))
        for fact in seen:
            seen[fact].add(facts[fact])
    if name == RULES_MODEL:  # this model gives the made up applicants enough options to see every case
        assert all(values == {True, False} for values in seen.values()), seen


def test_look_at_everyone_has_a_row_for_every_applicant_and_every_suggestion(models, meta):
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    sample = rejected(model, cutoff, 12)
    people, cards = look_at_everyone(model, cutoff, meta, sample, steps=7)
    assert list(people.index) == list(sample.index) and people.index.name == "applicant"
    assert list(people.columns) == ["options_found", "shown", "one_feature_fix", "two_different", "extra_steps",
                                    "missing_from_walk"]
    assert len(cards) == people["shown"].sum() > 0
    assert cards.groupby("applicant").size().to_dict() == people.loc[people["shown"] > 0, "shown"].to_dict()
    for index in sample.index:
        shown = suggest(model, cutoff, meta, None, sample.loc[[index]], steps=7)
        mine = cards[cards["applicant"] == index].reset_index(drop=True)
        pd.testing.assert_frame_equal(mine[CHANGEABLE], shown[CHANGEABLE])


# ---------------------------------------------------------------------------
# The tables. Six made up applicants under two models, with every number worked out by hand
# ---------------------------------------------------------------------------

FACTS = ["options_found", "shown", "one_feature_fix", "two_different", "extra_steps", "missing_from_walk"]
NOTHING = (0, 0, False, False, False, False)
UNDER_PLAIN = {
    101: (5, 3, True, True, False, True),     # the three closest would have left out the easiest
    102: (1, 1, True, False, False, False),   # one option, so there is no choice to make
    103: (4, 2, False, True, True, False),    # the closest is the easiest with extra steps
    104: (2, 2, True, False, False, False),   # one option is both the closest and the easiest
    105: NOTHING,
    106: NOTHING,
}
UNDER_RULES = {
    101: (9, 3, True, True, False, True),
    102: (3, 3, False, True, False, True),
    103: (6, 2, True, True, True, False),
    104: (2, 1, True, False, False, False),
    105: (1, 1, False, False, False, False),
    106: NOTHING,
}
# features changed and distance of every suggestion shown, by applicant
SHOWN_UNDER_PLAIN = {101: [(1, 1.0), (3, 2.0), (1, 4.0)], 102: [(1, 0.5)], 103: [(2, 3.0), (3, 3.5)],
                     104: [(1, 1.5), (2, 2.5)]}
SHOWN_UNDER_RULES = {101: [(1, 0.5), (2, 1.0), (1, 1.5)], 102: [(2, 1.0), (3, 2.0), (2, 4.0)],
                     103: [(2, 3.0), (1, 3.5)], 104: [(1, 2.5)], 105: [(3, 6.0)]}


def made_up_results(comparison: str = "Rules, same approval rate", **by_model) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_model = by_model or {PLAIN: (UNDER_PLAIN, SHOWN_UNDER_PLAIN), RULES: (UNDER_RULES, SHOWN_UNDER_RULES)}
    people, cards = [], []
    for model, (facts, shown) in by_model.items():
        people.append(pd.DataFrame.from_dict(facts, orient="index", columns=FACTS).rename_axis("applicant")
                      .assign(comparison=comparison, model=model))
        cards.append(pd.DataFrame([(applicant, *card) for applicant, mine in shown.items() for card in mine],
                                  columns=["applicant", "features_changed", "distance"])
                     .assign(clears_bar=True, comparison=comparison, model=model))
    return pd.concat(people), pd.concat(cards, ignore_index=True)


def only_row(table: pd.DataFrame, model: str) -> dict:
    return table[table["model"] == MODEL_NAMES[model]].iloc[0].to_dict()


def test_the_made_up_results_add_up():
    people, cards = made_up_results()
    for model, group in people.groupby("model"):
        shown = cards[cards["model"] == model].groupby("applicant").size()
        assert shown.to_dict() == group.loc[group["shown"] > 0, "shown"].to_dict()


def test_shown_table_is_out_of_everyone_sampled():
    table = shown_table(*made_up_results())
    assert list(table["model"]) == [MODEL_NAMES[PLAIN], MODEL_NAMES[RULES]]
    plain, rules = only_row(table, PLAIN), only_row(table, RULES)
    assert plain["applicants with a suggestion"] == "4 (66.7%)" and rules["applicants with a suggestion"] == "5 (83.3%)"
    assert plain["suggestions per applicant"] == "1.33" and rules["suggestions per applicant"] == "1.67"  # 8/6, 10/6
    assert plain["mean features changed"] == "1.75" and rules["mean features changed"] == "1.80"          # 14/8, 18/10
    assert plain["median distance"] == "2.25" and rules["median distance"] == "2.25"
    assert plain["applicants with a one feature fix"] == "3 (50.0%)"
    assert rules["applicants with a one feature fix"] == "3 (50.0%)"
    assert plain["suggestions that clear the bar"] == rules["suggestions that clear the bar"] == "100.0%"


def test_shown_table_counts_a_suggestion_that_misses_the_bar():
    people, cards = made_up_results()
    cards.loc[(cards["model"] == PLAIN) & (cards["applicant"] == 101), "clears_bar"] = False
    table = shown_table(people, cards)
    assert only_row(table, PLAIN)["suggestions that clear the bar"] == "62.5%"  # 5 of 8
    assert only_row(table, RULES)["suggestions that clear the bar"] == "100.0%"


def test_a_model_with_no_suggestion_for_anyone_gets_blanks():
    nobody = ({index: NOTHING for index in UNDER_PLAIN}, {})
    people, cards = made_up_results(**{PLAIN: nobody, RULES: (UNDER_RULES, SHOWN_UNDER_RULES)})
    plain = only_row(shown_table(people, cards), PLAIN)
    assert plain["applicants with a suggestion"] == "0 (0.0%)" and plain["suggestions per applicant"] == "0.00"
    assert plain["mean features changed"] == plain["median distance"] == plain["suggestions that clear the bar"] == ""
    assert only_row(count_table(people), PLAIN)["none"] == 6
    last = only_row(closest_and_easiest_table(people), PLAIN)
    assert last["applicants with 2+ options"] == 0 and last["easiest missing from the three closest that differ"] == ""


def test_count_table_splits_everyone_by_how_many_suggestions_they_see():
    table = count_table(made_up_results()[0])
    plain, rules = only_row(table, PLAIN), only_row(table, RULES)
    assert [plain[column] for column in ("sampled", "none", "one", "two", "three")] == [6, 2, 1, 2, 1]
    assert [rules[column] for column in ("sampled", "none", "one", "two", "three")] == [6, 1, 2, 1, 2]


def test_closest_and_easiest_table_only_counts_applicants_with_a_choice():
    table = closest_and_easiest_table(made_up_results()[0])
    plain, rules = only_row(table, PLAIN), only_row(table, RULES)
    assert plain["applicants with 2+ options"] == 3 and rules["applicants with 2+ options"] == 4
    assert plain["one option is both"] == 1 and plain["two different options"] == 2
    assert rules["one option is both"] == 1 and rules["two different options"] == 3
    column = "of those, one is the other with extra steps"
    assert plain[column] == rules[column] == 1
    assert plain["easiest missing from the three closest that differ"] == "1 (33.3%)"
    assert rules["easiest missing from the three closest that differ"] == "2 (50.0%)"


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def cells(text: str, heading: str) -> list:
    """The rows of the table under a heading, as lists of cells."""
    section = text[text.index(heading):].split("\n## ")[0]
    rows = [line for line in section.splitlines() if line.startswith("|")][2:]
    return [[cell.strip() for cell in row.split("|")[1:-1]] for row in rows]


def test_the_report_holds_every_table_and_states_its_limits():
    plain_only = {name: (UNDER_PLAIN, SHOWN_UNDER_PLAIN) for name in BASE_MODELS}
    parts = [made_up_results("Main comparison", **plain_only), made_up_results("Rules, own cutoffs"), made_up_results()]
    people, cards = pd.concat([part[0] for part in parts]), pd.concat([part[1] for part in parts], ignore_index=True)
    text = report(people, cards, steps=51)

    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert headings == ["# What the grid search shows", "## What is shown", "## How many suggestions an applicant sees",
                        "## The closest and the easiest"]
    assert "nan" not in text.lower()
    assert "shown at most 3 of them" in text and "with 51 values per feature" in text
    assert "a grid of 51 values per feature" in text and "a judgment call" in text
    assert "with 11 values per feature" in report(people, cards, steps=11)
    for heading in headings[1:]:
        table = cells(text, heading)
        assert len(table) == 7  # seven model runs
        assert [row[0] for row in table] == ["Main comparison"] * 3 + ["Rules, own cutoffs"] * 2 + \
            ["Rules, same approval rate"] * 2
    assert " 4 (66.7%) |" in text and " 1 (33.3%) |" in text and " 1.75 |" in text
    for name in MODEL_NAMES.values():
        assert name in text


# ---------------------------------------------------------------------------
# The whole script, on made up applicants in place of the Kaggle data
# ---------------------------------------------------------------------------

@pytest.fixture
def made_up_data(tmp_path, monkeypatch):
    """Point the script at 60 made up applicants, with 5 sampled per comparison. Returns the
    reports folder and the applicants."""
    val, test = (made_up_applicants(60, seed).assign(**{TARGET: lambda frame: frame["late_90"] > 1}) for seed in (7, 8))
    monkeypatch.setattr(search_summary, "prepare", lambda: (None, val, test, None, None))
    monkeypatch.setattr(search_summary, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(search_summary, "SAMPLED", 5)
    return tmp_path, val, test


def test_the_script_runs_end_to_end_on_the_applicants_of_the_published_runs(made_up_data, models, meta, monkeypatch,
                                                                            capsys):
    reports, val, test = made_up_data
    monkeypatch.setattr(sys, "argv", ["search_summary", "--steps", "5"])
    search_summary.main()
    assert "Wrote reports/search_summary_5_steps.md" in capsys.readouterr().out
    assert [file.name for file in reports.iterdir()] == ["search_summary_5_steps.md"]
    text = (reports / "search_summary_5_steps.md").read_text()
    assert "with 5 values per feature" in text and "nan" not in text.lower()

    shown, counts, choice = (cells(text, heading) for heading in
                             ("## What is shown", "## How many suggestions", "## The closest and the easiest"))
    expected = []
    for comparison, (names, _, same_approval_rate) in COMPARISONS.items():
        compared = {name: models[name] for name in names}
        cutoff = cutoffs(compared, meta, val, same_approval_rate)
        _, sample = sampled(compared, cutoff, test.drop(columns=TARGET), 5)
        for name in names:
            applicants = [sample.loc[[index]] for index in sample.index]
            every = [suggest(models[name], cutoff[name], meta, None, applicant, steps=5) for applicant in applicants]
            pools = [options(models[name], cutoff[name], meta, applicant, steps=5) for applicant in applicants]
            expected.append((comparison, MODEL_NAMES[name], every, pools))
    assert len(shown) == len(counts) == len(choice) == len(expected) == 7
    for row, count, last, (comparison, model, every, pools) in zip(shown, counts, choice, expected):
        assert row[:2] == count[:2] == last[:2] == [comparison, model]
        covered, cards = sum(len(mine) > 0 for mine in every), sum(len(mine) for mine in every)
        assert row[2] == f"{covered} ({covered / 5:.1%})" and row[3] == f"{cards / 5:.2f}"
        assert count[2:] == ["5", *(str(sum(len(mine) == n for mine in every)) for n in range(4))]
        assert last[2] == str(sum(len(pool) >= 2 for pool in pools))
    assert sum(int(row[2].split()[0]) for row in shown) > 0  # somebody is shown something


def test_the_default_grid_writes_the_main_report(made_up_data, monkeypatch, capsys):
    reports, _, _ = made_up_data
    monkeypatch.setattr(search_summary, "SAMPLED", 2)
    monkeypatch.setattr(sys, "argv", ["search_summary"])
    search_summary.main()
    assert "Wrote reports/search_summary.md" in capsys.readouterr().out
    assert "with 51 values per feature" in (reports / "search_summary.md").read_text()


def test_a_grid_needs_at_least_two_values_per_feature(made_up_data, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["search_summary", "--steps", "1"])
    with pytest.raises(SystemExit):
        search_summary.main()
    assert list(made_up_data[0].iterdir()) == []
