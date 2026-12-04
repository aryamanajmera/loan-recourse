"""Generate and score "what would change this decision" suggestions.

For one rejected applicant:
  1. DiCE proposes candidate counterfactuals by random search over the
     actionable features, inside ranges that respect ACTIONABLE in config.py.
  2. refine() cleans the candidates up: drop changes the flip doesn't need,
     pull each candidate back toward the applicant until it sits just inside
     approval, round it, check it against the model again and keep up to k
     options that are really different from each other, closest first.
  3. score() measures validity, sparsity and distance.

Run from the project root:  python -m src.recourse --n 500
"""
import argparse
import json
import os
import warnings
from contextlib import redirect_stderr, redirect_stdout

import dice_ml
import joblib
import numpy as np
import pandas as pd
from raiutils.exceptions import UserConfigValidationException

from .config import (
    ACTIONABLE, BASE_MODELS, FEATURES, INTEGER_FEATURES, MAX_INCREASE, MIN_SAVING, MODEL_NAMES,
    MODELS_DIR, REPORTS_DIR, ROUND_TO, SAFETY_MARGIN, SEED, TARGET,
)
from .effort import effort_score

ACTIONABLE_FEATURES = list(ACTIONABLE)


def load_model(name: str):
    return joblib.load(MODELS_DIR / f"{name}.joblib")


def load_meta() -> dict:
    return json.loads((MODELS_DIR / "meta.json").read_text())


def p_default(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X[FEATURES])[:, 1]


def make_explainer(model, meta: dict):
    """DiCE explainer built from feature ranges only, so no rows of data are needed at run time."""
    ranges = {f: [meta["feature_min"][f], meta["feature_max"][f]] for f in FEATURES}
    precision = {f: "int" for f in INTEGER_FEATURES}
    precision |= {"revolving_utilization": ["float", 3], "monthly_income": ["float", 0], "monthly_debt": ["float", 0]}
    data = dice_ml.Data(features=ranges, outcome_name=TARGET, type_and_precision=precision)
    return dice_ml.Dice(data, dice_ml.Model(model=model, backend="sklearn"), method="random")


def permitted_range(x: pd.Series) -> dict:
    """Where each actionable feature may move for this applicant. Features with no room are left out."""
    ranges = {}
    for feature, direction in ACTIONABLE.items():
        value = float(x[feature])
        low, high = (0.0, value) if direction == "down" else (value, value * (1 + MAX_INCREASE))
        if high > low:
            ranges[feature] = [low, high]
    return ranges


def dice_candidates(explainer, applicant: pd.DataFrame, threshold: float, n: int = 30, seed: int = SEED) -> pd.DataFrame:
    """Ask DiCE for up to n counterfactuals for a one row frame. Empty frame if it finds none."""
    ranges = permitted_range(applicant.iloc[0])
    if not ranges:
        return applicant.iloc[0:0]
    np.random.seed(seed)  # DiCE's random search draws from numpy's global generator
    try:
        # DiCE prints a progress bar and a message for every call, so mute it
        with warnings.catch_warnings(), open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            warnings.simplefilter("ignore")
            result = explainer.generate_counterfactuals(
                applicant[FEATURES], total_CFs=n, desired_class=0,
                features_to_vary=list(ranges), permitted_range=ranges,
                stopping_threshold=threshold - SAFETY_MARGIN, random_seed=seed, verbose=False,
            )
    except UserConfigValidationException:  # raised when no counterfactual is found
        return applicant.iloc[0:0]
    found = result.cf_examples_list[0].final_cfs_df
    if found is None:
        return applicant.iloc[0:0]
    return found[FEATURES].astype(applicant[FEATURES].dtypes.to_dict()).reset_index(drop=True)


def score(model, threshold: float, meta: dict, x: pd.Series, cfs: pd.DataFrame) -> pd.DataFrame:
    """Add validity, sparsity, distance and effort columns to counterfactuals for applicant x."""
    out = cfs.copy()
    delta = (cfs[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs()
    out["p_default"] = p_default(model, cfs) if len(cfs) else []
    out["valid"] = out["p_default"] < threshold                 # does the decision flip?
    out["features_changed"] = (delta > 1e-9).sum(axis=1)        # sparsity
    out["distance"] = (delta / pd.Series(meta["mad"])).sum(axis=1)  # proximity, in MADs. Lower = closer
    try:
        out["effort"] = [effort_score(x, row, meta) for _, row in cfs.iterrows()]
    except NotImplementedError:
        out["effort"] = np.nan
    return out


def sparsify(model, threshold: float, meta: dict, x: pd.Series, cfs: pd.DataFrame) -> pd.DataFrame:
    """Undo every change the flip doesn't need, trying the smallest changes first."""
    start = x[ACTIONABLE_FEATURES].to_numpy(dtype=float)
    values = cfs[ACTIONABLE_FEATURES].to_numpy(dtype=float)
    size = np.abs(values - start) / np.array([meta["mad"][f] for f in ACTIONABLE_FEATURES])
    order = np.argsort(size, axis=1)  # per row: feature positions from smallest change to largest
    rows = np.arange(len(cfs))
    trial = cfs.copy()
    for position in range(len(ACTIONABLE_FEATURES)):
        column = order[:, position]
        attempt = values.copy()
        attempt[rows, column] = start[column]
        trial[ACTIONABLE_FEATURES] = attempt
        still_approved = p_default(model, trial) < threshold
        values[still_approved] = attempt[still_approved]
    trial[ACTIONABLE_FEATURES] = values
    return trial


def shrink(model, threshold: float, x: pd.Series, cfs: pd.DataFrame, steps: int = 12) -> pd.DataFrame:
    """Bisect along the line from the applicant to each counterfactual and return the
    closest point on it that is still approved."""
    start = x[ACTIONABLE_FEATURES].to_numpy(dtype=float)
    direction = cfs[ACTIONABLE_FEATURES].to_numpy(dtype=float) - start
    low, high = np.zeros(len(cfs)), np.ones(len(cfs))  # share of the way to the counterfactual
    trial = cfs.copy()
    for _ in range(steps):
        mid = (low + high) / 2
        trial[ACTIONABLE_FEATURES] = start + mid[:, None] * direction
        approved = p_default(model, trial) < threshold
        high = np.where(approved, mid, high)
        low = np.where(approved, low, mid)
    trial[ACTIONABLE_FEATURES] = start + high[:, None] * direction
    return trial


def round_outward(x: pd.Series, cfs: pd.DataFrame) -> pd.DataFrame:
    """Round suggested values to friendly steps, always away from the applicant's
    current value so rounding can't undo the flip. Stays inside the permitted range."""
    out = cfs.copy()
    ranges = permitted_range(x)
    for feature, direction in ACTIONABLE.items():
        step = ROUND_TO[feature]
        changed = (out[feature] - x[feature]).abs() > 1e-9
        scaled = out.loc[changed, feature] / step
        rounded = ((np.floor(scaled) if direction == "down" else np.ceil(scaled)) * step).round(6)
        if feature in ranges:
            rounded = rounded.clip(*ranges[feature])
        out.loc[changed, feature] = rounded
    return out


def refine(model, threshold: float, meta: dict, applicant: pd.DataFrame, candidates: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Turn raw DiCE candidates into at most k clean, distinct, valid suggestions, closest first."""
    x = applicant.iloc[0]
    goal = threshold - SAFETY_MARGIN  # aim a little inside approval, not right on the line
    valid = candidates[p_default(model, candidates) < goal] if len(candidates) else candidates
    if valid.empty:
        return score(model, threshold, meta, x, valid)
    sparse = sparsify(model, goal, meta, x, valid)
    shrunk = round_outward(x, shrink(model, goal, x, sparse))
    rounded = round_outward(x, sparse)
    # Unrounded candidates are a last resort, kept only where rounding broke the flip.
    # That happens on models where risk can tick the wrong way over a small step.
    rounding_broke_it = p_default(model, rounded) >= goal
    pool = pd.concat([shrunk, rounded, sparse[rounding_broke_it]])
    scored = score(model, threshold, meta, x, pool.reset_index(drop=True))
    scored = scored[(scored["p_default"] < goal) & (scored["features_changed"] > 0)]
    scored = scored.sort_values("distance").reset_index(drop=True)

    # Walk from closest to farthest and keep options that are really different from each other
    change = (scored[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs().to_numpy()
    keep = []
    for i in range(len(scored)):
        same_features = any(((change[i] > 1e-9) == (change[j] > 1e-9)).all() for j in keep)
        redundant = any(not (change[i] < (1 - MIN_SAVING) * change[j]).any() for j in keep)
        if not same_features and not redundant:
            keep.append(i)
        if len(keep) == k:
            break
    return scored.loc[keep].reset_index(drop=True)


def suggest(model, threshold: float, meta: dict, explainer, applicant: pd.DataFrame, k: int = 3, seed: int = SEED) -> pd.DataFrame:
    """Suggestions for one rejected applicant (a one row frame). The app used this until the
    grid search in search.py took its place."""
    return refine(model, threshold, meta, applicant, dice_candidates(explainer, applicant, threshold, seed=seed), k)


def summarise(suggestions: pd.DataFrame, n_applicants: int) -> pd.DataFrame:
    rows = []
    for (model, stage), group in suggestions.groupby(["model", "stage"], sort=False):
        valid = group[group["valid"]]
        rows.append({
            "model": MODEL_NAMES[model],
            "stage": stage,
            "coverage": valid["applicant"].nunique() / n_applicants,  # applicants with at least one valid suggestion
            "validity": len(valid) / max(len(group), 1),              # returned suggestions that really flip the decision
            "options_per_applicant": len(valid) / n_applicants,       # out of k asked for
            "mean_features_changed": valid["features_changed"].mean(),
            "median_distance": valid["distance"].median(),
            # applicants who get a valid suggestion that changes a single feature
            "one_feature_fix": valid.loc[valid["features_changed"] == 1, "applicant"].nunique() / n_applicants,
        })
    return pd.DataFrame(rows)


def main():
    from .data import prepare
    from .train import evaluate

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500, help="rejected applicants to sample")
    parser.add_argument("--k", type=int, default=3, help="suggestions per applicant")
    parser.add_argument("--models", nargs="+", default=BASE_MODELS, choices=list(MODEL_NAMES),
                        help="models to compare. Default is the three in the main comparison")
    parser.add_argument("--tag", default="", help="added to the output file names, so a side experiment "
                                                  "doesn't overwrite the main results")
    parser.add_argument("--same-approval-rate", action="store_true",
                        help="give every model the cutoff that approves the same share of applicants as the "
                             "first model listed, so no model looks better on recourse just by being more lenient")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    _, val, test, _, _ = prepare()
    meta = load_meta()
    models = {name: load_model(name) for name in args.models}
    X = test[FEATURES]

    thresholds = {name: meta["thresholds"][name] for name in models}
    if args.same_approval_rate:
        reference = args.models[0]
        approval_rate = (p_default(models[reference], val) < thresholds[reference]).mean()
        for name in args.models[1:]:
            thresholds[name] = float(np.quantile(p_default(models[name], val), approval_rate))

    # How strict each model is at the cutoff used in this run, measured on the test set
    cutoffs = pd.DataFrame([
        {"model": MODEL_NAMES[name], **{key: value for key, value in
                                        evaluate(test[TARGET].to_numpy(), p_default(model, X), thresholds[name]).items()
                                        if key in ("threshold", "approval_rate", "precision", "recall")}}
        for name, model in models.items()
    ]).rename(columns={"threshold": "cutoff"})
    print(cutoffs.round(4).to_string(index=False) + "\n")

    # Use the same people for every model: applicants that all of the compared models reject
    rejected_by_all = np.all([p_default(m, X) >= thresholds[name] for name, m in models.items()], axis=0)
    sample = X[rejected_by_all]
    sample = sample.sample(min(args.n, len(sample)), random_state=SEED)
    print(f"{rejected_by_all.sum():,} test applicants rejected by all {len(models)} models, using {len(sample):,}")

    parts = []
    for name, model in models.items():
        threshold, explainer = thresholds[name], make_explainer(model, meta)
        for i, index in enumerate(sample.index):
            applicant = sample.loc[[index]]
            x = applicant.iloc[0]
            candidates = dice_candidates(explainer, applicant, threshold, seed=SEED + i)
            raw = score(model, threshold, meta, x, candidates.head(args.k))
            final = refine(model, threshold, meta, applicant, candidates, args.k)
            for stage, frame in (("dice_raw", raw), ("refined", final)):
                frame = frame.assign(model=name, stage=stage, applicant=index, rank=range(1, len(frame) + 1))
                for feature in ACTIONABLE_FEATURES:
                    frame[f"{feature}_before"] = x[feature]
                parts.append(frame)
        print(f"  done: {name}")

    suggestions = pd.concat(parts, ignore_index=True)
    summary = summarise(suggestions, len(sample))

    REPORTS_DIR.mkdir(exist_ok=True)
    suggestions.to_csv(REPORTS_DIR / f"recourse_suggestions{suffix}.csv", index=False)
    # Applicants with no suggestion at all have no row above, so keep the full list of who was sampled
    pd.Series(sample.index, name="applicant").to_csv(REPORTS_DIR / f"recourse_sample{suffix}.csv", index=False)
    (REPORTS_DIR / f"recourse_summary{suffix}.md").write_text(summary.round(3).to_markdown(index=False) + "\n")
    (REPORTS_DIR / f"recourse_cutoffs{suffix}.md").write_text(cutoffs.round(4).to_markdown(index=False) + "\n")
    print("\n" + summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
