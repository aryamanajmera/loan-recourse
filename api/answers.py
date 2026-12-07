"""How the API answers /score and /recourse.

Every risk the API returns comes from risk_of(), which reads the applicant the way the app
does. A suggestion is written in the caller's units, read back through the same function and
scored on its own before it goes out, so a caller who sends its changes to /score gets the
same risk on the same running service. The search scores thousands of points in one batch
and a batch can differ from a single score in the last digit, which is why nothing the
search scored is passed on as it stands.
"""
import numpy as np
import pandas as pd

from src.config import ACTIONABLE, SAFETY_MARGIN
from src.examples import to_frame
from src.search import card_names, lowest_point, obeys_rules, options, shortlist
from src.shared import ACTIONABLE_FEATURES, p_default, score

SHOWN = 3  # suggestions per applicant, as in the app


def risk_of(model, values: dict) -> float:
    """The model's risk for one applicant written in the caller's units (utilization as a
    whole percent). The one way the API scores anything."""
    return float(p_default(model, to_frame(values))[0])


def clears_margin(risk: float, cutoff: float) -> bool:
    """The contract's test for a suggestion, on the numbers the caller sees."""
    return risk < cutoff - SAFETY_MARGIN


def in_caller_units(values: dict, point: pd.Series) -> dict:
    """The applicant with the actionable features moved to where `point` has them, written the
    way a caller writes an applicant. Utilization goes back to a whole percent."""
    moved = dict(values)
    for feature in ACTIONABLE:
        value = float(point[feature])
        moved[feature] = round(value * 100) if feature == "revolving_utilization" else value
    return moved


def checked(model, cutoff: float, meta: dict, values: dict, point: pd.Series) -> dict:
    """A point the search found, as the caller would send it, scored on its own."""
    moved = in_caller_units(values, point)
    scores = score(model, cutoff, meta, to_frame(values).iloc[0], to_frame(moved)).iloc[0]
    changes = {feature: {"from": values[feature], "to": moved[feature]}
               for feature in ACTIONABLE if moved[feature] != values[feature]}
    return {"changes": changes, "risk": risk_of(model, moved),
            "distance": float(scores["distance"]), "effort": float(scores["effort"])}


def pick(model, cutoff: float, meta: dict, values: dict, steps: int, income_limit: float) -> list:
    """Up to SHOWN suggestions that clear the safety margin when scored on their own.

    They are picked from everything the search found the way the app picks them. A pick that
    misses the margin on its own score is set aside and the choice is made again from the
    options left, so the closest and the easiest of what is left are still among them."""
    applicant = to_frame(values)
    found = options(model, cutoff, meta, applicant, steps, income_limit)
    pool = score(model, cutoff, meta, applicant.iloc[0], found)
    change = (pool[ACTIONABLE_FEATURES] - applicant.iloc[0][ACTIONABLE_FEATURES].astype(float)).abs().to_numpy()
    distance, effort = pool["distance"].to_numpy(), pool["effort"].to_numpy()
    in_the_running = np.ones(len(pool), dtype=bool)
    verdicts = {}
    while True:
        left = np.flatnonzero(in_the_running)
        picks = left[shortlist(change[left], distance[left], effort[left], SHOWN)]
        for i in picks:
            if i not in verdicts:
                verdicts[i] = checked(model, cutoff, meta, values, pool.iloc[i])
        missed = [i for i in picks if not clears_margin(verdicts[i]["risk"], cutoff)]
        if not missed:
            return [verdicts[i] for i in picks]
        in_the_running[missed] = False


def score_answer(name: str, model, cutoff: float, values: dict) -> dict:
    risk = risk_of(model, values)
    return {"model": name, "decision": "approved" if risk < cutoff else "declined",
            "estimated_default_risk": risk, "approval_cutoff": cutoff}


def recourse_answer(name: str, model, cutoff: float, meta: dict, values: dict, steps: int,
                    income_limit: float) -> dict:
    """The /recourse answer for one applicant written in the caller's units."""
    answer = score_answer(name, model, cutoff, values)
    answer.update(suggestions=[], change_below_cutoff_found=None, no_suggestion_proven=None,
                  lowest_estimated_default_risk=None)
    if answer["decision"] == "approved":
        return answer
    shown = pick(model, cutoff, meta, values, steps, income_limit)
    if not shown:
        # The last resort: the best case under the model with rules, the lowest point the
        # search found under the others, scored on its own the way /score would score it.
        lowest = checked(model, cutoff, meta, values, lowest_point(model, to_frame(values), steps, income_limit).iloc[0])
        if lowest["changes"] and clears_margin(lowest["risk"], cutoff):
            shown = [lowest]
        else:
            answer.update(change_below_cutoff_found=lowest["risk"] < cutoff, no_suggestion_proven=obeys_rules(model),
                          lowest_estimated_default_risk=lowest["risk"])
            return answer
    labels = card_names([s["distance"] for s in shown], [s["effort"] for s in shown])
    answer["suggestions"] = [{"label": label, "changes": s["changes"], "estimated_default_risk_after": s["risk"],
                              "distance": s["distance"], "effort": s["effort"]} for label, s in zip(labels, shown)]
    return answer
