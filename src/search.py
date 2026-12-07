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
  4. suggest() shows up to k of them: the closest option, the easiest one by the effort
     score and then the closest of the rest that are different advice from those. It
     returns the same columns as the random search in recourse.py. card_names() says
     what to call each one.

The search is exhaustive to its resolution and no further. With STEPS = 51 each feature
moves 2% of its permitted range per step, so a pocket of approval narrower than that can
slip between two grid points.

The model with monotonic rules does not need the grid to know when nothing exists. If its
best case misses the bar, best_case.py proves no suggestion can clear it and the search
stops after one prediction.

Functions that build a permitted range take `income_limit`, which caps how high income may
go. The app and the report scripts leave it out. The API passes it.
"""
import numpy as np
import pandas as pd

from .best_case import best_case, best_case_fails, clears_bar
from .config import ACTIONABLE, MIN_SAVING, MONOTONE_RULES, SEED
from .shared import ACTIONABLE_FEATURES, p_default, permitted_range, round_outward, score

STEPS = 51       # values tried per feature, counting the applicant's own
FINE_STEPS = 10  # sharpening splits the last ladder step into this many smaller ones
SAME = 1e-9      # two changes, two distances or two efforts this close count as equal


def obeys_rules(model) -> bool:
    """True if the model was trained with config.MONOTONE_RULES. Only then does a failing
    best case prove that no suggestion exists."""
    final_step = model.steps[-1][1] if hasattr(model, "steps") else model
    return getattr(final_step, "monotone_constraints", None) == MONOTONE_RULES


def rounded(x: pd.Series, feature: str, values: np.ndarray, income_limit: float | None = None) -> np.ndarray:
    """Values of one feature rounded the way a suggestion is shown: to a friendly step,
    away from the applicant's current value and never past the end of the permitted range."""
    frame = pd.DataFrame({name: np.full(len(values), float(x[name])) for name in ACTIONABLE})
    frame[feature] = values
    return round_outward(x, frame, income_limit)[feature].to_numpy()


def ladders(x: pd.Series, steps: int = STEPS, income_limit: float | None = None) -> dict:
    """The values to try for each actionable feature. Every ladder starts at the applicant's
    own value and ends at the far end of the permitted range. A feature with no room to
    move has one value."""
    values = {feature: np.array([float(x[feature])]) for feature in ACTIONABLE}
    for feature, (low, high) in permitted_range(x, income_limit).items():
        far_end = low if ACTIONABLE[feature] == "down" else high
        ladder = np.linspace(float(x[feature]), far_end, steps)
        values[feature] = pd.unique(rounded(x, feature, ladder, income_limit))
    return values


def grid(applicant: pd.DataFrame, steps: int = STEPS, income_limit: float | None = None) -> pd.DataFrame:
    """Every combination of the ladder values for a one row frame. The first row is the
    applicant unchanged and the last row is the best case."""
    values = ladders(applicant.iloc[0], steps, income_limit)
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


def sharpen(model, threshold: float, x: pd.Series, points: pd.DataFrame, previous: np.ndarray,
            income_limit: float | None = None) -> pd.DataFrame:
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
        between = (near[:, None] + share * (far - near)[:, None]).ravel()
        inside = rounded(x, feature, between, income_limit).reshape(len(points), -1)
        trial[ACTIONABLE_FEATURES] = np.repeat(current, len(share), axis=0)
        trial[feature] = inside.ravel()
        clears = clears_bar(p_default(model, trial), threshold).reshape(inside.shape)
        closest = inside[rows, clears.argmax(axis=1)]  # smallest change first, so the first one that clears
        current[:, j] = np.where(clears.any(axis=1), closest, far)
    sharp = points.copy()
    sharp[ACTIONABLE_FEATURES] = current
    return sharp


def options(model, threshold: float, meta: dict, applicant: pd.DataFrame, steps: int = STEPS,
            income_limit: float | None = None) -> pd.DataFrame:
    """Every option the search found for one rejected applicant (a one row frame), closest
    first. The model has scored each one exactly as it is returned. An empty frame means no
    grid point clears the bar."""
    x = applicant.iloc[0]
    if obeys_rules(model) and best_case_fails(model, threshold, applicant, income_limit)[0]:
        return applicant.iloc[0:0]  # proven: nothing in the permitted range clears the bar
    values = ladders(x, steps, income_limit)
    shape = [len(ladder) for ladder in values.values()]
    points = grid(applicant, steps, income_limit)
    clears = clears_bar(p_default(model, points), threshold).reshape(shape)
    keep = np.flatnonzero(unbeaten(clears))
    if len(keep) == 0:
        return applicant.iloc[0:0]
    position = np.unravel_index(keep, shape)  # where each kept point sits on each ladder
    previous = np.column_stack([ladder[np.maximum(at - 1, 0)] for ladder, at in zip(values.values(), position)])
    found = sharpen(model, threshold, x, points.iloc[keep], previous, income_limit)
    change = (found[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs()
    change = change[(change > 1e-9).any(axis=1)]  # the applicant unchanged is not a suggestion
    distance = (change / pd.Series(meta["mad"])).sum(axis=1)
    return found.loc[distance.sort_values(kind="stable").index].reset_index(drop=True)


def lowest_risk(model, applicant: pd.DataFrame, steps: int = STEPS, income_limit: float | None = None) -> float:
    """The lowest risk the allowed changes reach for one applicant (a one row frame).

    For the model with monotonic rules this is the risk at the best case, which nothing in
    the permitted range can beat. For the other models it is the lowest risk on the grid and
    a point between two grid values can be lower.

    A suggestion has to clear the bar, which sits SAFETY_MARGIN below the cutoff. So an
    applicant with no suggestion is in one of two places and this number says which: nothing
    brings the risk under the cutoff at all, or something does but not by the margin. It
    comes back as a plain float, the way the app compares a risk with the cutoff."""
    points = best_case(applicant, income_limit) if obeys_rules(model) else grid(applicant, steps, income_limit)
    return float(p_default(model, points).min())


def lowest_point(model, applicant: pd.DataFrame, steps: int = STEPS, income_limit: float | None = None) -> pd.DataFrame:
    """The point lowest_risk() reads its risk from, as a one row frame: the best case for the
    model with monotonic rules and the lowest risk point on the grid for the others. When two
    grid points tie the one nearer the start of the grid wins."""
    if obeys_rules(model):
        return best_case(applicant, income_limit).reset_index(drop=True)
    points = grid(applicant, steps, income_limit)
    return points.iloc[[int(np.argmin(p_default(model, points)))]].reset_index(drop=True)


def pick_distinct(change: np.ndarray, k: int) -> list:
    """Positions of up to k options that are really different from each other, the way the
    random search picks them.

    `change` holds how far each option moves each actionable feature, with the options
    sorted closest first. This is the rule recourse.refine uses: walk from closest to
    farthest and skip an option that changes the same set of features as one already kept,
    or that does not ask for at least MIN_SAVING less on some feature than each one kept.

    suggest() does not pick this way. With every option on the table the walk often leaves
    out the easiest one. src/search_summary.py counts how often."""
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


def extra_steps(change: np.ndarray) -> np.ndarray:
    """Which options are another option with extra steps.

    `change` holds how far each option moves each actionable feature. The answer has a row
    and a column for every option. Row i, column j is True when option i changes every
    feature option j changes and at least one more, without asking for at least MIN_SAVING
    less than j on any feature j changes. Then i is the advice of j with extra steps."""
    moved = change > SAME
    changes_more = (moved[:, None] >= moved[None, :]).all(axis=2) & (moved[:, None] != moved[None, :]).any(axis=2)
    saves = ((change[:, None] <= (1 - MIN_SAVING) * change[None, :] + SAME) & moved[None, :]).any(axis=2)
    return changes_more & ~saves


def shortlist(change: np.ndarray, distance: np.ndarray, effort: np.ndarray, k: int) -> list:
    """Positions of the options to show, at most k of them, closest first.

    `change` holds how far each option moves each actionable feature. `distance` and
    `effort` are the two scores of each option. The closest option can still be hard to
    carry out, so it is always shown next to the easiest one:
      1. the closest option,
      2. the option with the lowest effort, unless the closest already has it,
      3. then, from closest to farthest, each option that is different advice from every
         option kept so far.

    Two options are the same advice when they change the same set of features or when one
    is the other with extra steps. An option that is a simpler option with extra steps is
    left out of step 3 as well, so the simpler one is shown and not the longer version."""
    if len(change) == 0 or k < 1:
        return []
    moved = change > SAME
    extra = extra_steps(change)
    same_advice = (moved[:, None] == moved[None, :]).all(axis=2) | extra | extra.T
    # Start with the options that change the fewest features, so an option is only left
    # out because of a simpler one that has not been left out itself.
    left_out = np.zeros(len(change), dtype=bool)
    for features_changed in range(2, change.shape[1] + 1):
        rows = moved.sum(axis=1) == features_changed
        left_out[rows] = (extra[rows] & ~left_out).any(axis=1)

    nearest = np.flatnonzero(distance <= distance.min() + SAME)
    keep = [int(nearest[effort[nearest].argmin()])]  # when several are equally close, the easiest of them
    if k >= 2 and effort[keep[0]] > effort.min() + SAME:
        lowest = np.flatnonzero(effort <= effort.min() + SAME)
        keep.append(int(lowest[distance[lowest].argmin()]))
    for i in np.argsort(distance, kind="stable"):
        if len(keep) == k:
            break
        if i not in keep and not left_out[i] and not same_advice[i, keep].any():
            keep.append(int(i))
    return sorted(keep, key=lambda i: (distance[i], i))


def card_names(distance: np.ndarray, effort: np.ndarray) -> list:
    """What to call each suggestion an applicant is shown: "Closest", "Easiest", "Closest
    and easiest" or "Another way". The easiest is the one with the lowest effort score.

    `distance` and `effort` are the two scores of the suggestions suggest() returned for
    one applicant, in any order. With room for two or more, shortlist() always shows the
    closest option and the easiest one, so the lowest of each score here is the lowest of
    everything the search found. Ties go the way shortlist() breaks them."""
    distance, effort = np.asarray(distance, dtype=float), np.asarray(effort, dtype=float)
    if len(distance) == 0:
        return []
    names = ["Another way"] * len(distance)
    nearest = np.flatnonzero(distance <= distance.min() + SAME)
    closest = int(nearest[effort[nearest].argmin()])
    if effort[closest] <= effort.min() + SAME:
        names[closest] = "Closest and easiest"
        return names
    lowest = np.flatnonzero(effort <= effort.min() + SAME)
    names[closest] = "Closest"
    names[int(lowest[distance[lowest].argmin()])] = "Easiest"
    return names


def suggest(model, threshold: float, meta: dict, explainer, applicant: pd.DataFrame, k: int = 3,
            seed: int = SEED, steps: int = STEPS) -> pd.DataFrame:
    """Up to k suggestions for one rejected applicant (a one row frame), closest first. They
    are the ones shortlist() picks out of everything the search found.

    Takes the same arguments as recourse.suggest and returns the same columns, so one can
    be swapped for the other. A grid needs no explainer and no seed, so both are ignored."""
    x = applicant.iloc[0]
    found = score(model, threshold, meta, x, options(model, threshold, meta, applicant, steps))
    change = (found[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs().to_numpy()
    keep = shortlist(change, found["distance"].to_numpy(), found["effort"].to_numpy(), k)
    return found.iloc[keep].reset_index(drop=True)
