"""The app itself, run without a browser.

Streamlit's AppTest runs app.py the way a visitor's session does and hands back what would be
on the page. These tests check that the page shows what the search returns: the same
suggestions under the right names, the right one of four messages when there is nothing to
suggest and no suggestions at all for an applicant who is approved.
"""
import pytest
from streamlit.testing.v1 import AppTest

from helpers import ALMOST_UNDER_PLAIN, ALMOST_UNDER_RULES, NO_WAY_OUT, RULES_MODEL
from src.config import MODEL_NAMES, ROOT, SAFETY_MARGIN
from src.examples import EXAMPLES, to_frame
from src.search import STEPS, card_names, lowest_risk, suggest

ALL_MODELS = pytest.mark.parametrize("name", list(MODEL_NAMES))
NAMES = {"**Closest**", "**Easiest**", "**Closest and easiest**", "**Another way**"}


@pytest.fixture
def page():
    """The page as it first loads: the first example under plain XGBoost."""
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not page.exception
    return page


def choose(page, radio: str, value: str):
    """Pick one of the choices of a radio button and let the page run again."""
    next(r for r in page.radio if r.label == radio).set_value(value).run()
    assert not page.exception
    return page


def start_from(page, example: str):
    page.selectbox(key="preset").set_value(example).run()
    assert not page.exception
    return page


def enter(page, applicant: dict, name: str):
    """Type an applicant of our own into the sidebar and pick a model."""
    for feature, value in applicant.items():
        page.session_state[feature] = value
    return choose(page, "Model", MODEL_NAMES[name])


def the_message(page) -> str:
    """The one message a declined applicant with no suggestion gets."""
    assert cards(page) == [] and not page.success
    message, = [warning.value for warning in page.warning]
    return message


def cards(page) -> list:
    """The suggestions on the page from top to bottom, each as (name, changes, small print)."""
    lines = [line.value for line in page.main.markdown]
    small_print = [line.value for line in page.main.caption if line.value.startswith("risk after")]
    found = []
    for line in lines:
        if line in NAMES:
            found.append((line.strip("*"), [], small_print[len(found)]))
        elif found and line.startswith("- ") and "→" in line:
            found[-1][1].append(line)
    assert len(found) == len(small_print)
    return found


def expected(models, meta, name: str, example: str, ranking: str = "distance") -> list:
    """The name and the small print of what the search returns, written the way the page writes them."""
    applicant = to_frame(EXAMPLES[example])
    shown = suggest(models[name], meta["thresholds"][name], meta, None, applicant)
    shown["name"] = card_names(shown["distance"], shown["effort"])
    return [(card["name"], f"risk after {card['p_default']:.1%} · distance {card['distance']:.2f} · effort {card['effort']:.2f}")
            for _, card in shown.sort_values(ranking, kind="stable").iterrows()]


def test_the_first_page_shows_the_declined_example_and_its_three_suggestions(page):
    shown = {metric.label: metric.value for metric in page.metric}
    assert shown["Decision"] == "Declined"
    first, second, third = cards(page)
    assert [first[0], second[0], third[0]] == ["Closest", "Another way", "Easiest"]
    assert first[1] == ["- Monthly debt payments: $1,900 → **$0**"]
    assert third[1] == ["- Credit card utilization: 95% → **58%**"]
    assert len(second[1]) == 3  # a bit of all three


@ALL_MODELS
def test_the_page_shows_what_the_search_returns(name, page, models, meta):
    choose(page, "Model", MODEL_NAMES[name])
    on_the_page = [(card[0], card[2]) for card in cards(page)]
    assert on_the_page == expected(models, meta, name, "Maxed out cards")
    assert 1 <= len(on_the_page) <= 3


@ALL_MODELS
def test_ranking_by_effort_puts_the_easiest_first_and_keeps_the_names(name, page, models, meta):
    choose(page, "Model", MODEL_NAMES[name])
    if len(cards(page)) < 2:
        assert not [r for r in page.radio if r.label == "Rank options by"]  # nothing to rank
        return
    by_distance = cards(page)
    by_effort = cards(choose(page, "Rank options by", "Effort"))
    assert [(card[0], card[2]) for card in by_effort] == expected(models, meta, name, "Maxed out cards", ranking="effort")
    assert by_distance[0][0] in ("Closest", "Closest and easiest")
    assert by_effort[0][0] in ("Easiest", "Closest and easiest")
    assert sorted(by_effort) == sorted(by_distance)  # the same suggestions in another order


def test_an_approved_applicant_gets_no_suggestions(page):
    start_from(page, "Solid record")
    assert {metric.label: metric.value for metric in page.metric}["Decision"] == "Approved"
    assert page.success and not page.warning and cards(page) == []


# ---------------------------------------------------------------------------
# Nothing to suggest. A suggestion needs the risk half a percentage point under the cutoff,
# so "no suggestion" can mean two things and the page has to say which
# ---------------------------------------------------------------------------

OPENING = "No allowed change lowers the risk enough to meet the app's safety margin for a suggestion."
SEARCHED = "The search found no allowed change that lowers the risk enough to meet the app's safety margin for a suggestion."
COULD_BE_APPROVED = "this applicant could still be approved"


def test_the_margin_the_messages_name_is_the_one_in_config():
    assert SAFETY_MARGIN == 0.005  # the messages call it half a percentage point


def test_under_the_rules_a_best_case_over_the_cutoff_is_called_proven(page, models, meta):
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    lowest = lowest_risk(model, to_frame(NO_WAY_OUT))
    assert lowest >= cutoff
    message = the_message(enter(page, NO_WAY_OUT, RULES_MODEL))
    assert message.startswith(OPENING + " With card utilization, debt payments and income moved as far as allowed")
    assert f"the risk would be {lowest:.1%}, which is not below the cutoff of {cutoff:.1%}." in message
    assert "that is proven" in message and COULD_BE_APPROVED not in message
    assert "something a suggestion can't touch" in message and "most likely" not in message


def test_under_the_rules_a_best_case_inside_the_margin_is_told_it_could_still_be_approved(page, models, meta):
    model, cutoff = models[RULES_MODEL], meta["thresholds"][RULES_MODEL]
    lowest = lowest_risk(model, to_frame(ALMOST_UNDER_RULES))
    assert cutoff - SAFETY_MARGIN <= lowest < cutoff
    message = the_message(enter(page, ALMOST_UNDER_RULES, RULES_MODEL))
    assert message.startswith(OPENING + " The app only suggests a change that brings the risk more than half a percentage point")
    assert f"the risk would be {lowest:.2%}. That is below the cutoff of {cutoff:.2%}, so {COULD_BE_APPROVED}" in message
    assert message.endswith("Under this model no other allowed change brings the risk lower than that.")
    assert "not below the cutoff" not in message and "payment history" not in message
    assert {metric.label: metric.value for metric in page.metric}["Decision"] == "Declined"


def test_without_the_rules_the_page_says_it_searched_and_does_not_call_it_proof(page, models, meta):
    model, cutoff = models["gradient_boosting"], meta["thresholds"]["gradient_boosting"]
    lowest = lowest_risk(model, to_frame(EXAMPLES["History of late payments"]))
    assert lowest >= cutoff
    message = the_message(start_from(page, "History of late payments"))  # plain XGBoost is the model the page opens on
    assert message.startswith(SEARCHED + " The lowest risk among the combinations it tried is")
    assert f"is {lowest:.1%}, which is not below the cutoff of {cutoff:.1%}." in message
    assert f"It tries up to {STEPS} values each" in message and "most likely something a suggestion can't touch" in message
    assert "proven" not in message and COULD_BE_APPROVED not in message


def test_without_the_rules_a_lowest_risk_inside_the_margin_is_told_it_could_still_be_approved(page, models, meta):
    model, cutoff = models["gradient_boosting"], meta["thresholds"]["gradient_boosting"]
    lowest = lowest_risk(model, to_frame(ALMOST_UNDER_PLAIN))
    assert cutoff - SAFETY_MARGIN <= lowest < cutoff
    message = the_message(enter(page, ALMOST_UNDER_PLAIN, "gradient_boosting"))
    assert message.startswith(SEARCHED + " The app only suggests a change")
    assert f"it tried is {lowest:.2%}. That is below the cutoff of {cutoff:.2%}, so {COULD_BE_APPROVED}" in message
    assert f"It tries up to {STEPS} values each" in message
    assert "proven" not in message and "not below the cutoff" not in message and "payment history" not in message


def test_under_the_rules_the_late_payments_example_still_gets_suggestions(page, models, meta):
    start_from(page, "History of late payments")
    choose(page, "Model", MODEL_NAMES[RULES_MODEL])
    assert not page.warning
    assert [(card[0], card[2]) for card in cards(page)] == expected(models, meta, RULES_MODEL, "History of late payments")
    # two suggestions are enough to be offered both rankings
    assert len(cards(page)) == 2 and [r for r in page.radio if r.label == "Rank options by"]
