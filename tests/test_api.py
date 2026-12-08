"""The API against its contract (notebooks/api_contract.md, signed off on 2026-12-04).

Most tests run the real models. The ones about a suggestion that misses the safety margin when
scored on its own, the last resort and server faults use stand-in models, because the real
ones rarely or never get there."""
import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse

from helpers import (ALMOST_UNDER_PLAIN, ALMOST_UNDER_RULES, NO_WAY_OUT, NOTHING_TO_CHANGE, RAISE_HURTS, RULES_MODEL,
                     ApprovesWhen, CountsRows, FixedRisk, made_up_applicants)
from api.answers import in_caller_units
from api.guards import UNNAMED, RateLimit, counted_as
from api.schemas import (EXAMPLE, INCOME_LIMIT, MODELS_EXAMPLE, RECOURSE_EXAMPLE, SCORE_EXAMPLE, MODEL_RULE, NOT_AN_OBJECT, NOT_JSON, NOT_SENT_AS_JSON, RULES,
                         SERVER_FAULT, Errors, Models, Recourse, Score, too_many)
from api.service import Settings, create_app
from src.best_case import best_case
from src.config import FEATURES, MODEL_NAMES, MONOTONE_RULES, ROOT, SAFETY_MARGIN
from src.examples import EXAMPLES, to_frame
from src.search import card_names, grid, ladders, lowest_point, lowest_risk, obeys_rules, options, shortlist, suggest
from src.shared import ACTIONABLE_FEATURES, p_default, permitted_range, score

# Income 70,000 a month: under the rules model the app's search suggests incomes above
# 100,000, which the API does not accept as input. The API's search stops at 100,000.
HIGH_EARNER = dict(revolving_utilization=95, monthly_income=70000, monthly_debt=3000, open_credit_lines=5,
                   real_estate_loans=1, age=25, dependents=1, late_30_59=1, late_60_89=1, late_90=0)
AT_THE_LIMIT = dict(HIGH_EARNER, monthly_income=100000)
CENTS = dict(EXAMPLES["Maxed out cards"], monthly_income=4217.35, monthly_debt=1903.37)


def caller_units(frame: pd.DataFrame) -> list:
    """Made up applicants written the way a caller writes them."""
    rows = []
    for _, x in frame.iterrows():
        values = {feature: int(x[feature]) for feature in FEATURES}
        values.update(revolving_utilization=round(x["revolving_utilization"] * 100),
                      monthly_income=float(x["monthly_income"]), monthly_debt=float(x["monthly_debt"]))
        rows.append(values)
    return rows


APPLICANTS = [*EXAMPLES.values(), NO_WAY_OUT, NOTHING_TO_CHANGE, RAISE_HURTS, ALMOST_UNDER_RULES, ALMOST_UNDER_PLAIN,
              HIGH_EARNER, AT_THE_LIMIT, CENTS, *caller_units(made_up_applicants(12, seed=3))]
CASES = [(name, i) for name in MODEL_NAMES for i in range(len(APPLICANTS))]


@pytest.fixture(scope="module")
def client(models, meta):
    return TestClient(create_app(Settings(rate_limit=100_000), models=models, meta=meta))


@pytest.fixture(scope="module")
def answers(client):
    """/score and /recourse for every model and applicant, asked once."""
    found = {}
    for name, i in CASES:
        body = dict(model=name, **APPLICANTS[i])
        found[name, i] = (client.post("/score", json=body), client.post("/recourse", json=body))
    return found


def applied(body: dict, suggestion: dict) -> dict:
    """The request a caller sends to check a suggestion: their own with its changes made."""
    return dict(body, **{field: change["to"] for field, change in suggestion["changes"].items()})


def check_promises(client, body: dict, answer: dict) -> None:
    """What the contract promises about any /recourse answer."""
    Recourse.model_validate(answer)
    cutoff, shown = answer["approval_cutoff"], answer["suggestions"]
    assert answer["decision"] == ("approved" if answer["estimated_default_risk"] < cutoff else "declined")
    assert len(shown) <= 3
    assert [s["distance"] for s in shown] == sorted(s["distance"] for s in shown)
    assert [s["label"] for s in shown] == card_names([s["distance"] for s in shown], [s["effort"] for s in shown])
    for s in shown:
        assert s["estimated_default_risk_after"] < cutoff - SAFETY_MARGIN
        assert s["changes"] and all(change["from"] == body[field] != change["to"] for field, change in s["changes"].items())
        again = client.post("/score", json=applied(body, s))
        assert again.status_code == 200
        assert again.json()["estimated_default_risk"] == s["estimated_default_risk_after"]
    the_rest = [answer[field] for field in ("change_below_cutoff_found", "no_suggestion_proven", "lowest_estimated_default_risk")]
    if answer["decision"] == "approved":
        assert shown == [] and the_rest == [None, None, None]
    elif shown:
        assert the_rest == [None, None, None]
    else:
        below, proven, lowest = the_rest
        assert below == (lowest < cutoff)
        assert not lowest < cutoff - SAFETY_MARGIN
        assert proven == (body["model"] == RULES_MODEL)


# ---------------------------------------------------------------------------
# /score
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, i", CASES)
def test_score_is_the_apps_decision(answers, models, meta, name, i):
    response = answers[name, i][0]
    assert response.status_code == 200
    answer = Score.model_validate(response.json()).model_dump()
    risk = float(p_default(models[name], to_frame(APPLICANTS[i]))[0])  # what the app shows
    cutoff = meta["thresholds"][name]
    assert answer == {"model": name, "decision": "approved" if risk < cutoff else "declined",
                      "estimated_default_risk": risk, "approval_cutoff": cutoff}
    assert list(response.json()) == ["model", "decision", "estimated_default_risk", "approval_cutoff"]


def test_a_risk_exactly_on_the_cutoff_is_declined(models, meta):
    client = stand_in_client(models, meta, FixedRisk(CUTOFF))
    assert client.post("/score", json=MAXED).json()["decision"] == "declined"
    assert stand_in_client(models, meta, FixedRisk(np.nextafter(CUTOFF, 0))).post("/score", json=MAXED).json()["decision"] == "approved"


def test_a_whole_number_written_with_a_decimal_point_is_the_same_number(client):
    plain = dict(EXAMPLE)
    pointed = {field: float(value) if field != "model" else value for field, value in plain.items()}
    assert client.post("/recourse", json=pointed).json() == client.post("/recourse", json=plain).json()


# ---------------------------------------------------------------------------
# /recourse on the real models
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, i", CASES)
def test_recourse_keeps_every_promise(client, answers, name, i):
    scored, response = answers[name, i]
    assert response.status_code == 200
    answer = response.json()
    assert {key: answer[key] for key in scored.json()} == scored.json()
    assert list(answer)[4:] == ["suggestions", "change_below_cutoff_found", "no_suggestion_proven",
                                "lowest_estimated_default_risk"]
    check_promises(client, dict(model=name, **APPLICANTS[i]), answer)


@pytest.mark.parametrize("name, i", [case for case in CASES if APPLICANTS[case[1]]["monthly_income"] * 1.5 <= INCOME_LIMIT])
def test_recourse_shows_what_the_app_shows(answers, models, meta, name, i):
    """Below the income limit the API's cards are the app's: the same changes, scores and names."""
    answer = answers[name, i][1].json()
    if answer["decision"] == "approved":
        return
    model, cutoff, applicant = models[name], meta["thresholds"][name], to_frame(APPLICANTS[i])
    cards = suggest(model, cutoff, meta, None, applicant)
    assert len(answer["suggestions"]) == len(cards)
    for card, label, s in zip(cards.to_dict("records"), card_names(cards["distance"], cards["effort"]), answer["suggestions"]):
        assert s["label"] == label
        assert in_caller_units(APPLICANTS[i], pd.Series(card)) == applied(APPLICANTS[i], s)
        assert (s["distance"], s["effort"]) == (card["distance"], card["effort"])
        assert s["estimated_default_risk_after"] == pytest.approx(card["p_default"], abs=1e-12)
    if not len(cards):
        assert answer["lowest_estimated_default_risk"] == pytest.approx(lowest_risk(model, applicant), abs=1e-12)


def test_known_answers(answers):
    def answer(name, values):
        return answers[name, next(i for i, a in enumerate(APPLICANTS) if a is values)][1].json()

    cards = answer("gradient_boosting", EXAMPLES["Maxed out cards"])["suggestions"]
    assert [(s["label"], {f: c["to"] for f, c in s["changes"].items()}) for s in cards] == [
        ("Closest", {"monthly_debt": 0.0}),
        ("Another way", {"revolving_utilization": 72, "monthly_debt": 1710.0, "monthly_income": 4830.0}),
        ("Easiest", {"revolving_utilization": 58})]
    assert '"revolving_utilization":{"from":95,"to":58}' in answers["gradient_boosting", 0][1].text  # whole percents

    late = answer("gradient_boosting", EXAMPLES["History of late payments"])
    assert late["suggestions"] == [] and late["change_below_cutoff_found"] is False
    assert late["no_suggestion_proven"] is False and round(late["lowest_estimated_default_risk"], 3) == 0.266

    stuck = answer(RULES_MODEL, NO_WAY_OUT)
    assert (stuck["change_below_cutoff_found"], stuck["no_suggestion_proven"]) == (False, True)
    assert stuck["lowest_estimated_default_risk"] == pytest.approx(0.345, abs=5e-4)
    almost = answer(RULES_MODEL, ALMOST_UNDER_RULES)
    assert (almost["suggestions"], almost["change_below_cutoff_found"], almost["no_suggestion_proven"]) == ([], True, True)
    almost = answer("gradient_boosting", ALMOST_UNDER_PLAIN)
    assert (almost["suggestions"], almost["change_below_cutoff_found"], almost["no_suggestion_proven"]) == ([], True, False)

    for name in MODEL_NAMES:  # no room on any dial: the lowest risk is the applicant's own
        nothing = answer(name, NOTHING_TO_CHANGE)
        if nothing["decision"] == "declined":
            assert nothing["suggestions"] == [] and nothing["change_below_cutoff_found"] is False
            assert nothing["lowest_estimated_default_risk"] == nothing["estimated_default_risk"]


def test_cents_come_back_as_sent(answers):
    answer = answers["gradient_boosting", APPLICANTS.index(CENTS)][1].json()
    changes = [s["changes"] for s in answer["suggestions"]]
    assert any("monthly_income" in c for c in changes) and any("monthly_debt" in c for c in changes)
    for c in changes:
        assert c.get("monthly_income", {"from": 4217.35})["from"] == 4217.35
        assert c.get("monthly_debt", {"from": 1903.37})["from"] == 1903.37


# ---------------------------------------------------------------------------
# The income limit
# ---------------------------------------------------------------------------

def test_the_income_limit_stops_income_at_100000():
    for income, top in [(50_000, 75_000), (66_666.67, 100_000.005), (70_000, 100_000), (100_000, None), (120_000, None)]:
        x = to_frame(dict(HIGH_EARNER, monthly_income=income)).iloc[0]
        ranges = permitted_range(x, income_limit=INCOME_LIMIT)
        expected = None if top is None else min(top, INCOME_LIMIT)
        assert ranges.get("monthly_income", [None, None])[1] == expected
        assert permitted_range(x)["monthly_income"] == [income, income * 1.5]  # the app has no limit


@pytest.mark.parametrize("limit", [INCOME_LIMIT, 99_995])
def test_the_best_case_and_the_grid_agree_under_the_limit(limit):
    for income in [4200, 70_000, 80_000, 99_993.5, 100_000, 120_000]:
        applicant = to_frame(dict(HIGH_EARNER, monthly_income=income))
        best = best_case(applicant, income_limit=limit)
        assert best["monthly_income"].iloc[0] == max(income, min(income * 1.5, limit))
        last = grid(applicant, 11, income_limit=limit).iloc[[-1]].reset_index(drop=True)
        pd.testing.assert_frame_equal(last, best.reset_index(drop=True), check_exact=True)
        assert ladders(applicant.iloc[0], 11, limit)["monthly_income"].max() <= max(income, limit)


def test_a_limit_out_of_reach_changes_nothing(models, meta):
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    for name, model in models.items():
        cutoff = meta["thresholds"][name]
        pd.testing.assert_frame_equal(options(model, cutoff, meta, applicant, income_limit=INCOME_LIMIT),
                                      options(model, cutoff, meta, applicant), check_exact=True)
        assert lowest_risk(model, applicant, income_limit=INCOME_LIMIT) == lowest_risk(model, applicant)


def rich_only(rules: bool):
    """Stands in for a model that only approves an income above 100,000."""
    model = ApprovesWhen(lambda X: X["monthly_income"] > INCOME_LIMIT)
    if rules:
        model.monotone_constraints = MONOTONE_RULES
    return model


def test_under_the_limit_the_proof_still_stops_after_one_prediction(meta):
    """With the limit the best case fails, so the search asks the model about one row."""
    model = rich_only(rules=True)
    model.steps = []
    counted = CountsRows(model)
    counted.steps = [("model", model)]
    applicant = to_frame(HIGH_EARNER)
    assert options(counted, 0.5, meta, applicant, income_limit=INCOME_LIMIT).empty and counted.rows == 1
    assert lowest_risk(counted, applicant, income_limit=INCOME_LIMIT) == 1.0
    assert not options(counted, 0.5, meta, applicant, steps=5).empty  # without the limit 105,000 is within reach
    assert lowest_risk(counted, applicant) == 0.0


@pytest.mark.parametrize("rules", [True, False])
def test_the_api_keeps_to_the_limit_when_nothing_is_found(models, meta, rules):
    """The search, the last resort and the lowest risk all stop at 100,000, so nothing clears."""
    name = RULES_MODEL if rules else "gradient_boosting"
    client = stand_in_client(models, meta, rich_only(rules), name=name)
    body = dict(model=name, **HIGH_EARNER)
    answer = client.post("/recourse", json=body).json()
    assert answer["suggestions"] == [] and answer["lowest_estimated_default_risk"] == 1.0
    assert (answer["change_below_cutoff_found"], answer["no_suggestion_proven"]) == (False, rules)
    check_promises(client, body, answer)


def test_sharpening_keeps_to_a_limit_off_the_rounding_steps(meta):
    """Income is rounded up to $10 steps. A limit of 99,995 is not on a step. Sharpening tries
    99,991.5 inside the last ladder step. That rounds up to 100,000 and the option has to stop
    at the limit."""
    model = ApprovesWhen(lambda X: X["monthly_income"] >= 99_995)
    found = options(model, 0.5, meta, to_frame(dict(HIGH_EARNER, monthly_income=98_000)), income_limit=99_995)
    assert found["monthly_income"].tolist() == [99_995]


def test_the_lowest_point_and_its_risk(models):
    """lowest_point() is where lowest_risk() reads its risk, with and without the limit."""
    for name, model in models.items():
        for values in (EXAMPLES["History of late payments"], NO_WAY_OUT, HIGH_EARNER, ALMOST_UNDER_PLAIN):
            applicant = to_frame(values)
            for limit in (None, INCOME_LIMIT):
                point = lowest_point(model, applicant, 11, limit)
                assert len(point) == 1 and list(point.columns) == FEATURES
                assert point["monthly_income"].iloc[0] <= max(values["monthly_income"], limit or np.inf)
                risk = lowest_risk(model, applicant, 11, limit)
                assert float(p_default(model, point)[0]) == pytest.approx(risk, abs=1e-12)
                if obeys_rules(model):
                    pd.testing.assert_frame_equal(point, best_case(applicant, limit), check_exact=True)
                else:
                    points = grid(applicant, 11, limit)
                    assert (points == point.iloc[0]).all(axis=1).any()
    rules = models[RULES_MODEL]
    assert lowest_point(rules, to_frame(HIGH_EARNER), income_limit=INCOME_LIMIT)["monthly_income"].iloc[0] == INCOME_LIMIT


def test_the_api_never_suggests_an_income_it_would_refuse(client, models, meta, answers):
    model, cutoff, applicant = models[RULES_MODEL], meta["thresholds"][RULES_MODEL], to_frame(HIGH_EARNER)
    assert options(model, cutoff, meta, applicant)["monthly_income"].max() > INCOME_LIMIT  # the app's search
    capped = options(model, cutoff, meta, applicant, income_limit=INCOME_LIMIT)
    assert HIGH_EARNER["monthly_income"] < capped["monthly_income"].max() <= INCOME_LIMIT
    for name in MODEL_NAMES:
        for values in (HIGH_EARNER, AT_THE_LIMIT):
            for s in answers[name, APPLICANTS.index(values)][1].json()["suggestions"]:
                assert s["changes"].get("monthly_income", {"to": 0})["to"] <= INCOME_LIMIT
                assert "monthly_income" not in s["changes"] or values is HIGH_EARNER


# ---------------------------------------------------------------------------
# Scored again on its own and the last resort (stand-in models)
# ---------------------------------------------------------------------------

class TwoFaced:
    """Stands in for a model. `batch` gives the risk when several rows are scored at once (as
    the search does) and `alone` when one row is scored by itself (as /score does). With
    `rules=True` it claims the monotonic rules, so the search treats it as that model."""

    def __init__(self, batch, alone, rules=False):
        self.batch, self.alone = batch, alone
        if rules:
            self.monotone_constraints = MONOTONE_RULES

    def predict_proba(self, X):
        risk = np.asarray(self.alone(X) if len(X) == 1 else self.batch(X), dtype=float)
        return np.column_stack([1 - risk, risk])


class Fickle:
    """Wraps a real model. A row `refuse` picks out gets risk 0.9 when scored by itself."""

    def __init__(self, model, refuse):
        self.model, self.steps, self.refuse = model, model.steps, refuse

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        if len(X) == 1 and self.refuse(X).iloc[0]:
            proba = np.array([[0.1, 0.9]])
        return proba


CUTOFF = 0.27  # for the stand-ins: the bar is 0.265
MAXED = dict(model="gradient_boosting", **EXAMPLES["Maxed out cards"])


def stand_in_client(models, meta, model, name="gradient_boosting", **settings):
    standing = dict(models, **{name: model})
    cutoffs = dict(meta["thresholds"], **{name: CUTOFF}) if not isinstance(model, Fickle) else meta["thresholds"]
    return TestClient(create_app(Settings(rate_limit=100_000, **settings), models=standing, meta=dict(meta, thresholds=cutoffs)))


def debt_paid(X):
    return X["monthly_debt"].to_numpy() == 0


def test_a_pick_that_misses_on_its_own_score_gives_way(models, meta):
    """Cards to 58% clears the bar in the search's batch and misses it scored alone. It is set
    aside and the cards are picked again from what is left, as the app would pick them."""
    real, cutoff = models["gradient_boosting"], meta["thresholds"]["gradient_boosting"]
    fickle = Fickle(real, lambda X: (X["revolving_utilization"] == 0.58) & (X["monthly_debt"] == 1900))
    answer = stand_in_client(models, meta, fickle).post("/recourse", json=MAXED).json()

    applicant = to_frame(EXAMPLES["Maxed out cards"])
    pool = score(real, cutoff, meta, applicant.iloc[0], options(real, cutoff, meta, applicant))
    pool = pool[~((pool["revolving_utilization"] == 0.58) & (pool["monthly_debt"] == 1900))].reset_index(drop=True)
    change = (pool[ACTIONABLE_FEATURES] - applicant.iloc[0][ACTIONABLE_FEATURES]).abs().to_numpy()
    expected = pool.iloc[shortlist(change, pool["distance"].to_numpy(), pool["effort"].to_numpy(), 3)]
    assert len(expected) == 3
    assert [applied(MAXED, s) for s in answer["suggestions"]] == [
        dict(MAXED, **in_caller_units(EXAMPLES["Maxed out cards"], row)) for _, row in expected.iterrows()]
    assert all(s["changes"] != {"revolving_utilization": {"from": 95, "to": 58}} for s in answer["suggestions"])
    assert [s["label"] for s in answer["suggestions"]] == card_names(expected["distance"], expected["effort"])
    check_promises(stand_in_client(models, meta, fickle), MAXED, answer)


def test_two_picks_that_miss_in_the_same_round_are_both_set_aside(models, meta, monkeypatch):
    """The closest option and the third pick both miss when scored alone, so both leave the
    running before the cards are picked again. If only the first left, the second would stay
    among the options. It would not be picked again, because the new closest option changes
    the same fields. It would still keep its own longer version off the list."""
    applicant = to_frame(EXAMPLES["Maxed out cards"])
    found = pd.concat([
        applicant.assign(monthly_debt=0.0),                                                      # the closest
        applicant.assign(monthly_debt=50.0, revolving_utilization=0.94),                         # the closest with an extra step
        applicant.assign(monthly_debt=500.0, revolving_utilization=0.85),                        # the third pick
        applicant.assign(monthly_debt=510.0, revolving_utilization=0.85, monthly_income=4300.0),  # the third with an extra step
        applicant.assign(revolving_utilization=0.58),                                            # the easiest
    ], ignore_index=True)
    monkeypatch.setattr("api.answers.options", lambda *arguments: found)

    def alone(X):
        """The applicant is declined and so are the closest option and the third pick."""
        unchanged = (X["monthly_debt"] == 1900) & (X["revolving_utilization"] == 0.95)
        return np.where(unchanged | X["monthly_debt"].isin([0, 500]), 0.9, 0.2)

    model = TwoFaced(batch=lambda X: np.full(len(X), 0.2), alone=alone)
    pool = score(model, CUTOFF, meta, applicant.iloc[0], found)
    change = (found[ACTIONABLE_FEATURES] - applicant.iloc[0][ACTIONABLE_FEATURES]).abs().to_numpy()
    assert list(shortlist(change, pool["distance"].to_numpy(), pool["effort"].to_numpy(), 3)) == [0, 2, 4]  # the first picks

    client = stand_in_client(models, meta, model)
    answer = client.post("/recourse", json=MAXED).json()
    assert [s["changes"] for s in answer["suggestions"]] == [
        {"revolving_utilization": {"from": 95, "to": 94}, "monthly_debt": {"from": 1900, "to": 50}},
        {"revolving_utilization": {"from": 95, "to": 85}, "monthly_debt": {"from": 1900, "to": 510},
         "monthly_income": {"from": 4200, "to": 4300}},
        {"revolving_utilization": {"from": 95, "to": 58}}]
    assert [s["label"] for s in answer["suggestions"]] == ["Closest", "Another way", "Easiest"]
    check_promises(client, MAXED, answer)


def test_every_pick_missing_leaves_the_lowest_point(models, meta):
    """Every option misses when scored alone. The lowest point on the grid misses too, so the
    answer says so with that point's own score."""
    model = TwoFaced(batch=lambda X: np.where(debt_paid(X), 0.20, 0.5), alone=lambda X: np.where(debt_paid(X), 0.268, 0.5))
    client = stand_in_client(models, meta, model)
    answer = client.post("/recourse", json=MAXED).json()
    assert answer["suggestions"] == []
    assert (answer["change_below_cutoff_found"], answer["no_suggestion_proven"]) == (True, False)
    assert answer["lowest_estimated_default_risk"] == 0.268
    check_promises(client, MAXED, answer)


@pytest.mark.parametrize("alone, below", [(0.268, True), (CUTOFF - SAFETY_MARGIN, True), (CUTOFF, False), (0.4, False)])
def test_no_option_anywhere(models, meta, alone, below):
    """Without the rules: nothing on the grid clears the bar and the lowest point scored alone
    misses it too. Its own score is the one reported."""
    model = TwoFaced(batch=lambda X: np.where(debt_paid(X), 0.2685, 0.5), alone=lambda X: np.where(debt_paid(X), alone, 0.5))
    client = stand_in_client(models, meta, model)
    answer = client.post("/recourse", json=MAXED).json()
    assert answer["suggestions"] == [] and answer["lowest_estimated_default_risk"] == alone
    assert (answer["change_below_cutoff_found"], answer["no_suggestion_proven"]) == (below, False)
    check_promises(client, MAXED, answer)


def test_the_last_resort_without_the_rules(models, meta):
    """Nothing on the grid clears the bar in the batch, but the lowest point does when scored
    alone. It becomes the one suggestion. The lowest point is the first on the grid with debt
    paid off and nothing else changed."""
    model = TwoFaced(batch=lambda X: np.where(debt_paid(X), 0.268, 0.5), alone=lambda X: np.where(debt_paid(X), 0.2, 0.5))
    client = stand_in_client(models, meta, model)
    answer = client.post("/recourse", json=MAXED).json()
    assert [(s["label"], s["changes"], s["estimated_default_risk_after"]) for s in answer["suggestions"]] == [
        ("Closest and easiest", {"monthly_debt": {"from": 1900.0, "to": 0.0}}, 0.2)]
    check_promises(client, MAXED, answer)


def every_dial_at_its_end(X):
    return (X["revolving_utilization"].to_numpy() == 0) & debt_paid(X) & (X["monthly_income"].to_numpy() == 6300)


@pytest.mark.parametrize("alone, below", [(0.268, True), (0.4, False)])
def test_under_the_rules_a_failing_best_case_is_proof(models, meta, alone, below):
    model = TwoFaced(batch=lambda X: np.full(len(X), 0.1), alone=lambda X: np.where(every_dial_at_its_end(X), alone, 0.5), rules=True)
    client = stand_in_client(models, meta, model, name=RULES_MODEL)
    body = dict(MAXED, model=RULES_MODEL)
    answer = client.post("/recourse", json=body).json()
    assert answer["suggestions"] == [] and answer["lowest_estimated_default_risk"] == alone
    assert (answer["change_below_cutoff_found"], answer["no_suggestion_proven"]) == (below, True)
    check_promises(client, body, answer)


def test_the_last_resort_under_the_rules(models, meta):
    """The search finds options in its batch and every one misses alone. The best case clears
    alone, so it is the one suggestion and nothing is called proven."""
    model = TwoFaced(batch=lambda X: np.where(X["revolving_utilization"].to_numpy() <= 0.5, 0.1, 0.5),
                     alone=lambda X: np.where(every_dial_at_its_end(X), 0.1, 0.5), rules=True)
    client = stand_in_client(models, meta, model, name=RULES_MODEL)
    body = dict(MAXED, model=RULES_MODEL)
    answer = client.post("/recourse", json=body).json()
    assert [(s["label"], s["changes"], s["estimated_default_risk_after"]) for s in answer["suggestions"]] == [
        ("Closest and easiest", {"revolving_utilization": {"from": 95, "to": 0}, "monthly_debt": {"from": 1900.0, "to": 0.0},
                                 "monthly_income": {"from": 4200.0, "to": 6300.0}}, 0.1)]
    assert answer["no_suggestion_proven"] is None
    check_promises(client, body, answer)


def test_the_rules_are_read_off_the_model(models, meta):
    plain = ApprovesWhen(lambda X: X["monthly_debt"] == 0)
    catalogue = stand_in_client(models, meta, plain, name=RULES_MODEL).get("/models").json()["models"]
    assert [m["can_prove_no_suggestion"] for m in catalogue] == [False] * 4


def test_one_search_at_a_time(models, meta):
    """Two /recourse requests at once: the model is never scoring for both at the same time."""
    busy, most = [0], [0]
    lock = threading.Lock()

    def slow(X):
        with lock:
            busy[0] += 1
            most[0] = max(most[0], busy[0])
        time.sleep(0.05)
        with lock:
            busy[0] -= 1
        return np.full(len(X), 0.5)

    client = stand_in_client(models, meta, TwoFaced(batch=slow, alone=slow))
    threads = [threading.Thread(target=client.post, args=("/recourse",), kwargs={"json": MAXED}) for _ in range(2)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert most[0] == 1


# ---------------------------------------------------------------------------
# Refusing a bad request
# ---------------------------------------------------------------------------

BAD_VALUES = {
    "revolving_utilization": [-1, 201, 95.5, 95.000001, "95", True, [95], {"value": 95}],
    "monthly_income": [-0.01, 100000.01, "4200", False],
    "monthly_debt": [-1, 1e6, "1900"],
    "open_credit_lines": [-1, 61, 4.5],
    "real_estate_loans": [-1, 21, 0.5],
    "age": [17, 101, 33.5, "33"],
    "dependents": [-1, 21, 1.5],
    "late_30_59": [-1, 21, 2.5],
    "late_60_89": [-1, 21, 0.1],
    "late_90": [-1, 21, 1e-9],
}
EDGES = {"revolving_utilization": [0, 200, 95.0], "monthly_income": [0, 100000, 0.01], "monthly_debt": [0, 100000, 1903.37],
         "open_credit_lines": [0, 60], "real_estate_loans": [0, 20], "age": [18, 100], "dependents": [0, 20],
         "late_30_59": [0, 20], "late_60_89": [0, 20], "late_90": [0, 20]}


@pytest.mark.parametrize("path", ["/score", "/recourse"])
@pytest.mark.parametrize("field, value", [(f, v) for f, values in BAD_VALUES.items() for v in values])
def test_a_value_that_breaks_its_rule_is_refused_by_name(client, path, field, value):
    response = client.post(path, json=dict(EXAMPLE, **{field: value}))
    assert response.status_code == 422
    assert response.json() == {"errors": [{"field": field, "message": RULES[field][3]}]}


@pytest.mark.parametrize("field, value", [(f, v) for f, values in EDGES.items() for v in values])
def test_the_ends_of_every_range_are_accepted(client, field, value):
    assert client.post("/score", json=dict(EXAMPLE, **{field: value})).status_code == 200


@pytest.mark.parametrize("value", [None, "Gradient_Boosting", "xgboost", ["gradient_boosting"], 1, ""])
def test_a_missing_or_unknown_model_lists_the_four(client, value):
    body = dict(EXAMPLE, model=value) if value is not None else {k: v for k, v in EXAMPLE.items() if k != "model"}
    for sent in (body, dict(EXAMPLE, model=None)):
        response = client.post("/recourse", json=sent)
        assert response.status_code == 422
        assert response.json() == {"errors": [{"field": "model", "message": MODEL_RULE}]}
    assert MODEL_RULE == ("model must be one of logistic_regression, gradient_boosting, neural_network "
                          "or gradient_boosting_monotone.")


def test_every_problem_at_once_in_the_order_of_the_fields(client):
    body = dict(EXAMPLE, model="XGBoost", age=None, late_90=2.5, revolving_utilization="95", incme=4200)
    del body["monthly_income"]
    response = client.post("/recourse", json=body)
    assert response.status_code == 422
    assert response.json() == {"errors": [
        {"field": "model", "message": MODEL_RULE},
        {"field": "revolving_utilization", "message": "revolving_utilization must be a whole percentage from 0 to 200."},
        {"field": "monthly_income", "message": "monthly_income is required."},
        {"field": "age", "message": "age is required."},
        {"field": "late_90", "message": "late_90 must be a whole number from 0 to 20."},
        {"field": "incme", "message": "incme is not a field this API accepts."}]}


def test_an_empty_object_names_all_eleven(client):
    response = client.post("/score", json={})
    assert [error["field"] for error in response.json()["errors"]] == ["model", *FEATURES]
    assert response.json()["errors"][1] == {"field": "revolving_utilization", "message": "revolving_utilization is required."}


@pytest.mark.parametrize("raw", [b'{"model":', b'', b'{"age": 33,}', b"{'age': 33}", b"\xff"])
def test_a_body_that_is_not_json_gets_400(client, raw):
    response = client.post("/recourse", content=raw, headers={"Content-Type": "application/json"})
    assert (response.status_code, response.json()) == (400, {"errors": [{"field": None, "message": NOT_JSON}]})


@pytest.mark.parametrize("raw", [b"[1, 2]", b'"hello"', b"42", b"null", b"true"])
def test_json_that_is_not_an_object_gets_422(client, raw):
    response = client.post("/score", content=raw, headers={"Content-Type": "application/json"})
    assert (response.status_code, response.json()) == (422, {"errors": [{"field": None, "message": NOT_AN_OBJECT}]})


@pytest.mark.parametrize("headers", [{}, {"Content-Type": "text/plain"}, {"Content-Type": "application/x-www-form-urlencoded"}])
def test_json_sent_as_something_else_gets_415(client, headers):
    response = client.post("/score", content=b'{"model": "gradient_boosting"}', headers=headers)
    assert (response.status_code, response.json()) == (415, {"errors": [{"field": None, "message": NOT_SENT_AS_JSON}]})


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1" + "0" * 400])
def test_numbers_json_should_not_hold_are_refused(client, literal):
    raw = '{"model": "gradient_boosting", "revolving_utilization": 95, "monthly_income": %s, "monthly_debt": 1900, ' \
          '"open_credit_lines": 4, "real_estate_loans": 0, "age": 33, "dependents": 1, "late_30_59": 2, ' \
          '"late_60_89": 0, "late_90": 0}' % literal
    response = client.post("/score", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json() == {"errors": [{"field": "monthly_income", "message": RULES["monthly_income"][3]}]}


def test_an_error_never_quotes_a_value(client):
    response = client.post("/recourse", json=dict(EXAMPLE, monthly_income=123456.78, age=17.25, model="secret_model"))
    assert response.status_code == 422
    assert not any(text in response.text for text in ("123456", "17.25", "secret_model"))


def test_unknown_paths_and_methods(client):
    missing = client.get("/scores")
    assert missing.status_code == 404
    Errors.model_validate(missing.json())
    assert missing.json()["errors"][0]["field"] is None
    for path, method in [("/score", "get"), ("/recourse", "put"), ("/models", "post"), ("/health", "delete")]:
        wrong = getattr(client, method)(path)
        assert wrong.status_code == 405 and "allow" in wrong.headers
        assert wrong.json() == {"errors": [{"field": None, "message": f"{path} does not accept {method.upper()} requests."}]}


# ---------------------------------------------------------------------------
# /models, /health, the docs page and the settings
# ---------------------------------------------------------------------------

def test_models(client, models, meta):
    answer = client.get("/models").json()
    Models.model_validate(answer)
    assert answer == {"models": [{"name": name, "label": label, "approval_cutoff": meta["thresholds"][name],
                                  "can_prove_no_suggestion": obeys_rules(models[name])}
                                 for name, label in MODEL_NAMES.items()]}
    assert [m["can_prove_no_suggestion"] for m in answer["models"]] == [False, False, False, True]


def test_health_scores_nothing(models, meta):
    never = TwoFaced(batch=lambda X: 1 / 0, alone=lambda X: 1 / 0)
    client = TestClient(create_app(Settings(rate_limit=1), models={name: never for name in MODEL_NAMES}, meta=meta))
    for _ in range(5):
        assert (client.get("/health").status_code, client.get("/health").json()) == (200, {"status": "ok"})


def test_the_docs_page_carries_the_rules(models, meta):
    client = TestClient(create_app(Settings(steps=26), models=models, meta=meta))
    spec = client.get("/openapi.json").json()
    assert set(spec["paths"]) == {"/score", "/recourse", "/models", "/health"}
    assert "up to 26 values" in spec["info"]["description"]
    applicant = spec["components"]["schemas"]["Applicant"]
    assert applicant["required"] == ["model", *FEATURES] and applicant["additionalProperties"] is False
    for field, (low, high, whole_only, _) in RULES.items():
        rule = applicant["properties"][field]
        assert (rule["minimum"], rule["maximum"], rule.get("multipleOf")) == (low, high, 1 if whole_only else None)
    assert applicant["examples"] == [EXAMPLE]
    schemas = spec["components"]["schemas"]
    assert [schemas[name]["examples"] for name in ("Score", "Recourse", "Models")] == [[SCORE_EXAMPLE], [RECOURSE_EXAMPLE], [MODELS_EXAMPLE]]
    for path in ("/score", "/recourse"):
        for status, answer in spec["paths"][path]["post"]["responses"].items():
            shown = answer["content"]["application/json"]
            if status != "200":  # every error status links its shape and shows an example of what it sends
                assert shown["schema"] == {"$ref": "#/components/schemas/Errors"}
                Errors.model_validate(shown["example"])
    assert client.get("/docs").status_code == 200
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"


def test_the_examples_on_the_docs_page_are_real_answers(client):
    """The example answers are what the API returns for the example applicant, number for number."""
    assert client.post("/score", json=EXAMPLE).json() == SCORE_EXAMPLE
    assert client.post("/recourse", json=EXAMPLE).json() == RECOURSE_EXAMPLE
    assert client.get("/models").json() == MODELS_EXAMPLE
    bad = client.post("/score", json=dict(EXAMPLE, age=17, late_90=None)).json()
    spec = client.get("/openapi.json").json()
    assert spec["paths"]["/score"]["post"]["responses"]["422"]["content"]["application/json"]["example"] == bad


def test_settings_from_the_environment():
    assert Settings.from_env({}) == Settings()
    settings = Settings.from_env({"ALLOWED_ORIGINS": " https://a.example , https://b.example,", "RATE_LIMIT": "5",
                                  "RATE_WINDOW": "30", "SEARCH_STEPS": "26"})
    assert settings == Settings(("https://a.example", "https://b.example"), 5, 30.0, 26)
    assert settings.client_header == "" == Settings.from_env({"CLIENT_HEADER": " "}).client_header  # no header unless one is named
    assert Settings.from_env({"CLIENT_HEADER": " CF-Connecting-IP "}) == Settings(client_header="CF-Connecting-IP")
    for bad in [{"RATE_LIMIT": "0"}, {"RATE_WINDOW": "0"}, {"SEARCH_STEPS": "1"}, {"RATE_LIMIT": "lots"},
                {"CLIENT_HEADER": "CF Connecting IP"}, {"CLIENT_HEADER": "CF-Connecting-IP: 198.51.100.7"},
                {"CLIENT_HEADER": "CF-Connecting-IP,X-Real-IP"}]:
        with pytest.raises(ValueError):
            Settings.from_env(bad)


def test_cors_only_for_the_sites_allowed(models, meta):
    site = "https://site.example"
    client = TestClient(create_app(Settings(allowed_origins=(site,), rate_limit=1), models=models, meta=meta))
    assert client.get("/health", headers={"Origin": site}).headers["access-control-allow-origin"] == site
    assert "access-control-allow-origin" not in client.get("/health", headers={"Origin": "https://other.example"}).headers
    preflight = client.options("/recourse", headers={"Origin": site, "Access-Control-Request-Method": "POST",
                                                     "Access-Control-Request-Headers": "content-type"})
    assert preflight.status_code == 200 and "POST" in preflight.headers["access-control-allow-methods"]
    client.post("/score", json=EXAMPLE, headers={"Origin": site})
    refused = client.post("/score", json=EXAMPLE, headers={"Origin": site})
    assert refused.status_code == 429  # a refusal the site can still read
    assert refused.headers["access-control-allow-origin"] == site and "retry-after" in refused.headers["access-control-expose-headers"].lower()
    plain = TestClient(create_app(Settings(), models=models, meta=meta))
    assert "access-control-allow-origin" not in plain.get("/health", headers={"Origin": site}).headers


# ---------------------------------------------------------------------------
# The rate limit
# ---------------------------------------------------------------------------

def test_the_rate_limit_through_the_service(models, meta):
    client = TestClient(create_app(Settings(rate_limit=3, rate_window=60), models=models, meta=meta))
    assert [client.post("/score", json=EXAMPLE).status_code for _ in range(2)] == [200, 200]
    assert client.post("/recourse", json={}).status_code == 422  # a bad request counts too
    refused = client.post("/recourse", json=EXAMPLE)
    assert refused.status_code == 429 and 59 <= int(refused.headers["retry-after"]) <= 60
    assert refused.json() == {"errors": [{"field": None, "message": too_many(int(refused.headers["retry-after"]))}]}
    assert all(client.get(path).status_code == 200 for path in ["/health", "/models", "/docs"] * 3)


def call(app, client="1.2.3.4", path="/score", headers=()) -> tuple:
    """One request straight into an ASGI app: the status, the headers and the body. `headers`
    holds the request's own, as pairs of a name and a value."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": path, "client": (client, 5000),
             "headers": [(name.lower().encode(), value.encode()) for name, value in headers],  # a server lowers the names
             "query_string": b"", "root_path": "", "scheme": "http", "server": ("test", 80), "http_version": "1.1"}
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"], dict(sent[0]["headers"]), b"".join(m.get("body", b"") for m in sent[1:])


def test_the_rate_limit_window_slides():
    now = [0.0]
    limited = RateLimit(Starlette(routes=[]), limit=3, window=60, paths={"/score"}, clock=lambda: now[0])
    limited.app = PlainTextResponse("ok")
    for t in (0, 10, 20):
        now[0] = t
        assert call(limited)[0] == 200
    now[0] = 30.5
    status, headers, body = call(limited)
    assert (status, headers[b"retry-after"]) == (429, b"30")
    assert b"Try again in 30 seconds." in body
    assert call(limited, client="5.6.7.8")[0] == 200  # another client has its own count
    assert call(limited, path="/health")[0] == 200     # other paths are never counted
    now[0] = 59.5
    status, headers, body = call(limited)
    assert (status, headers[b"retry-after"]) == (429, b"1") and b"Try again in 1 second." in body
    now[0] = 60
    assert call(limited)[0] == 200  # the request at 0 has left the window


def test_quiet_clients_are_forgotten():
    now = [0.0]
    limited = RateLimit(PlainTextResponse("ok"), limit=2, window=60, paths={"/score"}, clock=lambda: now[0])
    for i in range(500):
        call(limited, client=f"10.0.{i // 256}.{i % 256}")
    now[0] = 61
    call(limited, client="10.9.9.9")
    assert list(limited.recent) == ["10.9.9.9"]


# ---------------------------------------------------------------------------
# The rate limit behind a proxy
# ---------------------------------------------------------------------------

ONE, OTHER = "198.51.100.7", "203.0.113.9"  # two callers, from the ranges set aside for examples
PROXIES = ("10.0.0.1", "10.0.0.2", "10.0.0.3")
HEADER = "CF-Connecting-IP"


def behind_a_proxy(limit: int, client_header: str = HEADER, app=PlainTextResponse("ok")):
    """A rate limit told which header the proxy writes the caller's address into, with a way to
    send it a request: through which proxy and with which values of that header."""
    limited = RateLimit(app, limit=limit, window=60, paths={"/score"}, clock=lambda: 0.0, client_header=client_header)

    def status(proxy: str, *callers, **more) -> int:
        return call(limited, client=proxy, headers=[*((HEADER, caller) for caller in callers), *more.items()])[0]
    return limited, status


@pytest.mark.parametrize("named", [HEADER, HEADER.lower(), "Cf-Connecting-Ip"])
def test_behind_a_proxy_callers_are_told_apart_by_the_header_it_sets(named):
    limited, status = behind_a_proxy(limit=2, client_header=named)
    # one caller is one client through whichever proxy the requests arrive
    assert [status(proxy, ONE) for proxy in PROXIES] == [200, 200, 429]
    # and two callers behind the same proxy are two clients
    assert [status(PROXIES[0], OTHER), status(PROXIES[0], OTHER), status(PROXIES[0], OTHER)] == [200, 200, 429]
    assert list(limited.recent) == [ONE, OTHER]


def test_no_other_header_is_read():
    limited, status = behind_a_proxy(limit=1)
    assert status(PROXIES[0], ONE, **{"X-Forwarded-For": OTHER, "X-Real-IP": OTHER}) == 200
    assert status(PROXIES[0], ONE, **{"X-Forwarded-For": "192.0.2.1", "Forwarded": "for=192.0.2.2"}) == 429
    assert list(limited.recent) == [ONE]


def test_without_the_setting_no_header_is_read():
    """A service that is not behind a proxy cannot believe a header, because the caller writes it."""
    limited, status = behind_a_proxy(limit=1, client_header="")
    assert [status("192.0.2.1", ONE), status("192.0.2.1", OTHER), status("192.0.2.1")] == [200, 429, 429]
    assert list(limited.recent) == ["192.0.2.1"]
    assert RateLimit(PlainTextResponse("ok"), limit=1, window=60, paths={"/score"}).header == b""  # and that is the default


@pytest.mark.parametrize("callers", [(), (ONE, OTHER), (ONE, ONE), ("",), ("unknown",), (f"{ONE}, {OTHER}",), (f"{ONE}:5000",)],
                         ids=["missing", "twice", "the same twice", "empty", "a word", "a list", "with a port"])
def test_requests_without_exactly_one_address_in_the_header_share_one_count(callers):
    """Whichever proxy they arrive through. Counting them by their connection would give them
    one count for each address the proxy connects from."""
    limited, status = behind_a_proxy(limit=2)
    assert [status(proxy, *callers) for proxy in PROXIES] == [200, 200, 429]
    assert list(limited.recent) == [UNNAMED]
    assert status(PROXIES[0], ONE) == 200  # which takes no room from a caller the proxy did name


def test_every_request_the_proxy_did_not_name_is_in_the_same_count():
    limited, status = behind_a_proxy(limit=3)
    assert [status(PROXIES[0]), status(PROXIES[1], ONE, OTHER), status(PROXIES[2], "unknown"), status(PROXIES[0], "")] == [200, 200, 200, 429]
    assert [status(PROXIES[0], ONE), status(PROXIES[0], OTHER)] == [200, 200] and list(limited.recent) == [UNNAMED, ONE, OTHER]
    assert counted_as(UNNAMED) is None  # no address a proxy can name is counted under that
    assert limited.client({"headers": [], "client": None}) == UNNAMED  # even a request with no connection address


def test_what_an_address_is_counted_under():
    assert counted_as(ONE) == ONE == counted_as(f" {ONE} ")
    assert counted_as("::ffff:198.51.100.7") == ONE  # the same IPv4 address in its IPv6 form
    # an IPv6 address is counted with the rest of its /64. The next /64 is someone else
    assert counted_as("2001:db8:1:2:3:4:5:6") == "2001:db8:1:2::/64" == counted_as("2001:DB8:1:2::9")
    assert counted_as("2001:db8:1:3:3:4:5:6") == "2001:db8:1:3::/64"
    for text in ("", "unknown", f"{ONE}, {OTHER}", f"{ONE}:5000", "[2001:db8::1]", "198.51.100", "198.51.100.7.1"):
        assert counted_as(text) is None


def test_ipv6_callers_are_counted_by_their_64():
    limited, status = behind_a_proxy(limit=2)
    assert [status(PROXIES[0], "2001:db8:1:2::1"), status(PROXIES[1], "2001:db8:1:2:aaaa:bbbb:cccc:dddd"),
            status(PROXIES[2], "2001:db8:1:2::3")] == [200, 200, 429]
    assert status(PROXIES[0], "2001:db8:1:3::1") == 200
    assert list(limited.recent) == ["2001:db8:1:2::/64", "2001:db8:1:3::/64"]


def test_the_request_is_passed_on_as_it_came():
    """Only the rate limit reads the header. What the service and the server's access log are
    given still says the connection came from the proxy."""
    passed_on = []

    async def service(scope, receive, send):
        passed_on.append((scope["client"], scope["headers"]))
        await PlainTextResponse("ok")(scope, receive, send)
    limited, status = behind_a_proxy(limit=5, app=service)
    assert status(PROXIES[0], ONE) == 200
    assert passed_on == [((PROXIES[0], 5000), [(b"cf-connecting-ip", ONE.encode())])]


def test_the_rate_limit_behind_a_proxy_through_the_service(models, meta, caplog):
    def statuses(client, *callers) -> list:
        return [client.post("/score", json=EXAMPLE, headers={HEADER: caller} if caller else {}).status_code for caller in callers]
    client = TestClient(create_app(Settings(rate_limit=2, client_header=HEADER), models=models, meta=meta))
    with caplog.at_level(logging.DEBUG):
        assert statuses(client, ONE, ONE, ONE, OTHER, ONE, None) == [200, 200, 429, 200, 429, 200]
        assert statuses(client, None, None, "unknown", OTHER) == [200, 429, 429, 200]  # without an address: one count for all
    assert ONE not in caplog.text and OTHER not in caplog.text  # nothing the service logs names a caller
    plain = TestClient(create_app(Settings(rate_limit=2), models=models, meta=meta))  # as the service is set up by default
    assert statuses(plain, ONE, OTHER, ONE, OTHER, None) == [200, 200, 429, 429, 429]


def test_a_callers_address_never_reaches_the_log(tmp_path):
    """The real server with the header named. Its access log shows where each connection came
    from, which behind a proxy is the proxy. The address in the header is in no line of it."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy this machine may have

    def status(path: str, caller: str | None = None) -> int:
        asked = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(EXAMPLE).encode() if caller else None,
                                       headers={"Content-Type": "application/json", HEADER: caller} if caller else {})
        try:
            with direct.open(asked, timeout=60) as answer:
                return answer.status
        except urllib.error.HTTPError as refused:
            return refused.code

    def up() -> bool:
        try:
            return status("/health") == 200
        except OSError:
            time.sleep(0.05)
            return False

    with open(tmp_path / "log", "w") as log:
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(port)], cwd=ROOT,
                                  env={**os.environ, "CLIENT_HEADER": HEADER, "RATE_LIMIT": "1"}, stdout=log, stderr=subprocess.STDOUT)
        try:
            assert any(up() for _ in range(1200)), "the server did not start"
            assert [status("/score", "198.51.100.77"), status("/score", "198.51.100.77"), status("/score", "203.0.113.99")] == [200, 429, 200]
        finally:
            server.terminate()
            server.wait(30)
    logged = (tmp_path / "log").read_text()
    assert logged.count('"POST /score HTTP/1.1" 200') == 2 and logged.count('"POST /score HTTP/1.1" 429') == 1
    assert "127.0.0.1:" in logged and "198.51.100" not in logged and "203.0.113" not in logged


# ---------------------------------------------------------------------------
# Server faults and the logs
# ---------------------------------------------------------------------------

class Breaks:
    """Stands in for a model and fails with an error that quotes the applicant."""

    def predict_proba(self, X):
        raise ValueError(f"cannot score income {X['monthly_income'].iloc[0]} at age {X['age'].iloc[0]}")


@pytest.mark.parametrize("path", ["/score", "/recourse"])
def test_a_fault_keeps_the_values_out_of_the_logs(models, meta, caplog, capfd, path):
    client = stand_in_client(models, meta, Breaks())
    body = dict(MAXED, monthly_income=98765.43, monthly_debt=13579.24)
    with caplog.at_level(logging.DEBUG):
        response = client.post(path, json=body)
    assert (response.status_code, response.json()) == (500, {"errors": [{"field": None, "message": SERVER_FAULT}]})
    logged = caplog.text + "".join(capfd.readouterr())
    assert f"Server fault on POST {path}: ValueError at" in logged and "predict_proba" in logged
    assert "service.py" in logged and "answers.py" in logged and "routing.py" not in logged
    assert not any(text in logged for text in ("98765", "13579", "cannot score"))


# ---------------------------------------------------------------------------
# What the server process loads
# ---------------------------------------------------------------------------

START_THE_SERVICE = """
import os, sys, json
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_info
import api.main
client = TestClient(api.main.app)
body = {"model": "gradient_boosting", "revolving_utilization": 95, "monthly_income": 4200, "monthly_debt": 1900,
        "open_credit_lines": 4, "real_estate_loans": 0, "age": 33, "dependents": 1, "late_30_59": 2, "late_60_89": 0, "late_90": 0}
assert client.post("/recourse", json=body).status_code == 200
print(json.dumps({
    "loaded": sorted(m for m in sys.modules if m.split(".")[0] in ("dice_ml", "raiutils", "streamlit", "matplotlib", "tabulate")
                     or m == "src.recourse"),
    "threads": sorted({pool["num_threads"] for pool in threadpool_info()}),
    "omp": os.environ.get("OMP_NUM_THREADS"),
    "origins": api.main.app.user_middleware[0].kwargs["allow_origins"],
}))
"""


def test_the_server_process():
    """api.main as uvicorn loads it, in a fresh process: no DiCE, no Streamlit, one thread for
    the models and settings read from the environment."""
    env = {key: value for key, value in __import__("os").environ.items() if not key.endswith("_NUM_THREADS")}
    env["ALLOWED_ORIGINS"] = "https://site.example"
    done = subprocess.run([sys.executable, "-c", START_THE_SERVICE], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    seen = __import__("json").loads(done.stdout.strip().splitlines()[-1])
    assert seen == {"loaded": [], "threads": [1], "omp": "1", "origins": ["https://site.example"]}


def test_the_server_pins_the_models_packages_as_the_app_does():
    def pins(name):
        lines = (ROOT / name).read_text().splitlines()
        return dict(line.split("==") for line in lines if "==" in line and not line.startswith("#"))
    app, server = pins("requirements.txt"), pins("requirements-api.txt")
    shared = {"numpy", "pandas", "scikit-learn", "xgboost", "joblib"}
    assert {name: server[name] for name in shared} == {name: app[name] for name in shared}
    assert not {"dice-ml", "streamlit", "matplotlib", "tabulate"} & set(server)
