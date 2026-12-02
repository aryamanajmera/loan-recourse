"""Exhaustive recourse search: check every combination on a grid, not a random sample.

For one rejected applicant:
  1. ladders() gives each feature a suggestion may change a ladder of STEPS values, from
     where the applicant stands to the far end of the permitted range. Each value is
     rounded the way a suggestion is shown.
  2. grid() builds every combination of those values and the model scores all of them
     in one call.
  3. options() keeps the points that clear the bar and drops any point that another one
     beats by asking for the same or less on every feature. A grid point can overshoot
     by up to one ladder step, so each point left is sharpened: every feature is pulled
     back inside that last step as far as the model allows.
  4. suggest() returns up to k of them that are really different from each other, closest
     first, with the same columns as the random search in recourse.py.

The search is exhaustive to its resolution and no further. With STEPS = 51 each feature
moves 2% of its permitted range per step, so a pocket of approval narrower than that can
slip between two grid points.

The model with monotonic rules does not need the grid to know when nothing exists. If its
best case misses the bar, best_case.py proves no suggestion can clear it and the search
stops after one prediction.
"""
import numpy as np
import pandas as pd

from .best_case import best_case_fails, clears_bar
from .config import ACTIONABLE, MIN_SAVING, MONOTONE_RULES, SEED
from .recourse import ACTIONABLE_FEATURES, p_default, permitted_range, round_outward, score

STEPS = 51       # values tried per feature, counting the applicant's own
FINE_STEPS = 10  # sharpening splits the last ladder step into this many smaller ones


def obeys_rules(model) -> bool:
    """True if the model was trained with config.MONOTONE_RULES. Only then does a failing
    best case prove that no suggestion exists."""
    final_step = model.steps[-1][1] if hasattr(model, "steps") else model
    return getattr(final_step, "monotone_constraints", None) == MONOTONE_RULES


def rounded(x: pd.Series, feature: str, values: np.ndarray) -> np.ndarray:
    """Values of one feature rounded the way a suggestion is shown: to a friendly step,
    away from the applicant's current value and never past the end of the permitted range."""
    frame = pd.DataFrame({name: np.full(len(values), float(x[name])) for name in ACTIONABLE})
    frame[feature] = values
    return round_outward(x, frame)[feature].to_numpy()


def ladders(x: pd.Series, steps: int = STEPS) -> dict:
    """The values to try for each actionable feature. Every ladder starts at the applicant's
    own value and ends at the far end of the permitted range. A feature with no room to
    move has one value."""
    values = {feature: np.array([float(x[feature])]) for feature in ACTIONABLE}
    for feature, (low, high) in permitted_range(x).items():
        far_end = low if ACTIONABLE[feature] == "down" else high
        values[feature] = pd.unique(rounded(x, feature, np.linspace(float(x[feature]), far_end, steps)))
    return values


def grid(applicant: pd.DataFrame, steps: int = STEPS) -> pd.DataFrame:
    """Every combination of the ladder values for a one row frame. The first row is the
    applicant unchanged and the last row is the best case."""
    values = ladders(applicant.iloc[0], steps)
    mesh = np.meshgrid(*values.values(), indexing="ij")
    points = applicant.loc[applicant.index.repeat(mesh[0].size)].reset_index(drop=True)
    for feature, column in zip(values, mesh):
        points[feature] = column.ravel()
    return points


def unbeaten(clears: np.ndarray) -> np.ndarray:
    """Which grid points are worth keeping. `clears` has one axis per actionable feature and
    says which points clear the bar. Position 0 on an axis is the applicant's own value and
    every step along it asks for more.

    A point is beaten when another point that clears the bar asks for the same or less on
    every feature. Returns True for the points that clear the bar and are not beaten."""
    reach = clears
    for axis in range(clears.ndim):
        reach = np.logical_or.accumulate(reach, axis=axis)  # some point at or before this one clears
    beaten = np.zeros_like(clears)
    for axis in range(clears.ndim):
        one_step_back = np.roll(reach, 1, axis=axis)
        one_step_back[(slice(None),) * axis + (0,)] = False  # nothing sits before position 0
        beaten |= one_step_back
    return clears & ~beaten


def sharpen(model, threshold: float, x: pd.Series, points: pd.DataFrame, previous: np.ndarray) -> pd.DataFrame:
    """Pull grid points that clear the bar back toward the applicant, one feature at a time.

    `previous` holds, for every point and feature, the ladder value one step closer to the
    applicant. That last ladder step is split into FINE_STEPS smaller ones and the feature
    moves to the smallest change among them that still clears the bar. If none does it
    stays where it is. Every value tried is rounded first, so a point that comes back was
    checked exactly as it would be shown."""
    share = np.linspace(0, 1, FINE_STEPS + 1)[1:-1]  # inside the last step, both ends left out
    current = points[ACTIONABLE_FEATURES].to_numpy(dtype=float)
    rows = np.arange(len(points))
    trial = points.loc[points.index.repeat(len(share))].reset_index(drop=True)
    for j, feature in enumerate(ACTIONABLE_FEATURES):
        near, far = previous[:, j], current[:, j].copy()
        inside = rounded(x, feature, (near[:, None] + share * (far - near)[:, None]).ravel()).reshape(len(points), -1)
        trial[ACTIONABLE_FEATURES] = np.repeat(current, len(share), axis=0)
        trial[feature] = inside.ravel()
        clears = clears_bar(p_default(model, trial), threshold).reshape(inside.shape)
        closest = inside[rows, clears.argmax(axis=1)]  # smallest change first, so the first one that clears
        current[:, j] = np.where(clears.any(axis=1), closest, far)
    sharp = points.copy()
    sharp[ACTIONABLE_FEATURES] = current
    return sharp


def options(model, threshold: float, meta: dict, applicant: pd.DataFrame, steps: int = STEPS) -> pd.DataFrame:
    """Every option the search found for one rejected applicant (a one row frame), closest
    first. The model has scored each one exactly as it is returned. An empty frame means no
    grid point clears the bar."""
    x = applicant.iloc[0]
    if obeys_rules(model) and best_case_fails(model, threshold, applicant)[0]:
        return applicant.iloc[0:0]  # proven: nothing in the permitted range clears the bar
    values = ladders(x, steps)
    shape = [len(ladder) for ladder in values.values()]
    points = grid(applicant, steps)
    clears = clears_bar(p_default(model, points), threshold).reshape(shape)
    keep = np.flatnonzero(unbeaten(clears))
    if len(keep) == 0:
        return applicant.iloc[0:0]
    position = np.unravel_index(keep, shape)  # where each kept point sits on each ladder
    previous = np.column_stack([ladder[np.maximum(at - 1, 0)] for ladder, at in zip(values.values(), position)])
    found = sharpen(model, threshold, x, points.iloc[keep], previous)
    change = (found[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs()
    change = change[(change > 1e-9).any(axis=1)]  # the applicant unchanged is not a suggestion
    distance = (change / pd.Series(meta["mad"])).sum(axis=1)
    return found.loc[distance.sort_values(kind="stable").index].reset_index(drop=True)


def pick_distinct(change: np.ndarray, k: int) -> list:
    """Positions of up to k options that are really different from each other.

    `change` holds how far each option moves each actionable feature, with the options
    sorted closest first. This is the rule recourse.refine uses: walk from closest to
    farthest and skip an option that changes the same set of features as one already kept,
    or that does not ask for at least MIN_SAVING less on some feature than each one kept."""
    moved = change > 1e-9
    in_the_running = np.ones(len(change), dtype=bool)
    keep = []
    while len(keep) < k and in_the_running.any():
        i = int(in_the_running.argmax())  # the closest option still in the running
        keep.append(i)
        same_features = (moved == moved[i]).all(axis=1)
        saves_something = (change < (1 - MIN_SAVING) * change[i]).any(axis=1)
        in_the_running &= ~same_features & saves_something
    return keep


def suggest(model, threshold: float, meta: dict, explainer, applicant: pd.DataFrame, k: int = 3,
            seed: int = SEED, steps: int = STEPS) -> pd.DataFrame:
    """Up to k suggestions for one rejected applicant (a one row frame), closest first.

    Takes the same arguments as recourse.suggest and returns the same columns, so one can
    be swapped for the other. A grid needs no explainer and no seed, so both are ignored."""
    x = applicant.iloc[0]
    found = options(model, threshold, meta, applicant, steps)
    change = (found[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs().to_numpy()
    return score(model, threshold, meta, x, found.iloc[pick_distinct(change, k)].reset_index(drop=True))
