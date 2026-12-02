"""Audit the published recourse numbers against the exhaustive search.

Every recourse number published so far is what the random search in recourse.py happened
to find. A random search can miss a suggestion that exists, so those numbers measure the
search as well as the model. This script puts the same applicants through the grid search
in search.py and reports what moves.

It covers the three published comparisons. For each one it rebuilds the 500 sampled
applicants, reads what the random search found for them from the file src.recourse saved
and runs the grid search on every applicant. Every share is out of the 500 sampled,
whether or not a search found anything for them.

Run from the project root, after the three recourse runs being audited:
  python -m src.recourse --n 500
  python -m src.recourse --models gradient_boosting gradient_boosting_monotone --tag monotone
  python -m src.recourse --models gradient_boosting gradient_boosting_monotone --tag monotone_matched --same-approval-rate
  python -m src.search_audit      # about 15 minutes, writes reports/search_audit.md
"""
import argparse
import time

import numpy as np
import pandas as pd

from .best_case import best_case_fails, clears_bar
from .config import ACTIONABLE, BASE_MODELS, FEATURES, MODEL_NAMES, REPORTS_DIR, ROUND_TO, SEED
from .data import prepare
from .recourse import ACTIONABLE_FEATURES, load_meta, load_model, p_default, permitted_range, score
from .search import STEPS, grid, ladders, obeys_rules, options

PLAIN, RULES = "gradient_boosting", "gradient_boosting_monotone"
SAMPLED = 500                    # applicants per comparison, as in the published runs
RESAMPLES = 2000                 # bootstrap resamples behind an interval
SAME = 1e-9                      # two distances or two efforts this close count as equal
NEAR_TOTAL_CUT = 0.9             # share of debt payments that counts as cutting nearly all of them
RESOLUTIONS = [11, 26, 51, 101]  # values per feature in the resolution check

# The published comparisons: the models compared, the tag src.recourse was run with and
# whether every model was given the approval rate of the first one listed.
COMPARISONS = {
    "Main comparison": (BASE_MODELS, "", False),
    "Rules, own cutoffs": ([PLAIN, RULES], "monotone", False),
    "Rules, same approval rate": ([PLAIN, RULES], "monotone_matched", True),
}

# Why a suggestion from the random search can be closer than every one the grid found
UNROUNDED, BETWEEN, ON_GRID = "an unrounded value", "a value between two grid values", "a grid point"


# ---------------------------------------------------------------------------
# The applicants and what the random search found for them
# ---------------------------------------------------------------------------

def cutoffs(models: dict, meta: dict, val: pd.DataFrame, same_approval_rate: bool) -> dict:
    """The cutoff each model had in a published run, worked out the way src.recourse does.
    Every model keeps its own cutoff, unless the run matched approval rates. Then each model
    after the first gets the cutoff that approves the same share of validation applicants
    as the first."""
    thresholds = {name: meta["thresholds"][name] for name in models}
    if same_approval_rate:
        reference, *others = models
        approval_rate = (p_default(models[reference], val) < thresholds[reference]).mean()
        for name in others:
            thresholds[name] = float(np.quantile(p_default(models[name], val), approval_rate))
    return thresholds


def sampled(models: dict, thresholds: dict, X: pd.DataFrame, n: int = SAMPLED) -> tuple[int, pd.DataFrame]:
    """How many applicants every model rejects and the n of them a published run used.
    The draw is the one src.recourse makes, so the same applicants come back."""
    rejected_by_all = np.all([p_default(model, X) >= thresholds[name] for name, model in models.items()], axis=0)
    sample = X[rejected_by_all]
    return int(rejected_by_all.sum()), sample.sample(min(n, len(sample)), random_state=SEED)


def saved_suggestions(tag: str, models: dict, sample: pd.DataFrame) -> pd.DataFrame:
    """The suggestions src.recourse saved for one comparison. Stops if the file is missing
    or was not made from these models and these applicants."""
    suffix = f"_{tag}" if tag else ""
    path = REPORTS_DIR / f"recourse_suggestions{suffix}.csv"
    if not path.exists():
        raise SystemExit(f"reports/{path.name} not found. Run the src.recourse commands at the top of "
                         "src/search_audit.py first.")
    suggestions = pd.read_csv(path)
    sample_file = REPORTS_DIR / f"recourse_sample{suffix}.csv"
    same_models = set(suggestions["model"]) <= set(models)
    same_applicants = set(suggestions["applicant"]) <= set(sample.index)
    if sample_file.exists():
        same_applicants &= pd.read_csv(sample_file)["applicant"].tolist() == sample.index.tolist()
    if not (same_models and same_applicants):
        raise SystemExit(f"reports/{path.name} does not match the applicants this audit rebuilt, so it was "
                         "made with other models, cutoffs or settings. Rerun the src.recourse command for it.")
    return suggestions


def random_search(suggestions: pd.DataFrame, name: str, applicants: pd.Index) -> pd.DataFrame:
    """What the random search found under one model, one row per sampled applicant: whether
    there is a suggestion and, if so, the closest one."""
    kept = suggestions[(suggestions["model"] == name) & (suggestions["stage"] == "refined") & suggestions["valid"]]
    closest = kept.sort_values("distance", kind="stable").drop_duplicates("applicant").set_index("applicant")
    found = closest.reindex(applicants)[["distance", *ACTIONABLE_FEATURES]]
    found.insert(0, "covered", applicants.isin(closest.index))
    return found


# ---------------------------------------------------------------------------
# What the grid search finds
# ---------------------------------------------------------------------------

def grid_search(model, threshold: float, meta: dict, applicant: pd.DataFrame, steps: int = STEPS) -> dict:
    """What the grid search finds for one rejected applicant (a one row frame).

    Closest and easiest are both taken over everything search.options returns, not over the
    few suggestions an app would show. That is enough to find the lowest effort on the
    grid: a point options() dropped asks for at least as much on every feature as one it
    kept, so it cannot take less effort."""
    x = applicant.iloc[0]
    pool = score(model, threshold, meta, x, options(model, threshold, meta, applicant, steps))
    if pool.empty:
        return {"grid_covered": False, "options_found": 0}
    closest, lowest = pool["distance"].min(), pool["effort"].min()
    easiest = pool.loc[pool["effort"].idxmin()]
    debt_now = float(x["monthly_debt"])
    return {
        "grid_covered": True,
        "options_found": len(pool),
        "grid_distance": closest,
        "lowest_effort": lowest,
        # is some option both the closest and the easiest?
        "easiest_is_closest": bool(((pool["distance"] <= closest + SAME) & (pool["effort"] <= lowest + SAME)).any()),
        # share of debt payments the easiest option asks the applicant to cut
        "easiest_debt_cut": 1 - float(easiest["monthly_debt"]) / debt_now if debt_now > 0 else np.nan,
    }


def why_closer(x: pd.Series, suggestion: pd.Series, steps: int = STEPS) -> str:
    """Why a suggestion can be closer than every option the grid found for applicant x.

    Either it holds a value no suggestion from the grid could show, because the random
    search fell back to an unrounded one, or one of its values lies between two neighbouring
    grid values. A suggestion made only of grid values cannot be closer, so ON_GRID would
    mean the grid search has a fault."""
    far_end = {feature: low if ACTIONABLE[feature] == "down" else high
               for feature, (low, high) in permitted_range(x).items()}
    tried = ladders(x, steps)
    moved = [feature for feature in ACTIONABLE if abs(suggestion[feature] - x[feature]) > SAME]

    def is_rounded(feature):
        in_steps = suggestion[feature] / ROUND_TO[feature]
        return np.isclose(in_steps, np.round(in_steps), atol=1e-6) or np.isclose(suggestion[feature], far_end[feature])

    if not all(is_rounded(feature) for feature in moved):
        return UNROUNDED
    if not all(np.isclose(tried[feature], suggestion[feature]).any() for feature in moved):
        return BETWEEN
    return ON_GRID


def audit(model, threshold: float, meta: dict, sample: pd.DataFrame, random: pd.DataFrame,
          steps: int = STEPS) -> pd.DataFrame:
    """One row per sampled applicant under one model: what each search found. `random` is
    what random_search returned for the same applicants."""
    rows = []
    for index in sample.index:
        applicant = sample.loc[[index]]
        row = grid_search(model, threshold, meta, applicant, steps)
        found = random.loc[index]
        closer = row["grid_covered"] and found["covered"] and found["distance"] < row["grid_distance"] - SAME
        row["random_closer_with"] = why_closer(applicant.iloc[0], found, steps) if closer else ""
        rows.append(row)
    out = pd.DataFrame(rows, index=sample.index, columns=[
        "grid_covered", "options_found", "grid_distance", "lowest_effort", "easiest_is_closest",
        "easiest_debt_cut", "random_closer_with",
    ])
    out.insert(0, "random_distance", random["distance"].to_numpy())
    out.insert(0, "random_covered", random["covered"].to_numpy())
    out["best_case_fails"] = best_case_fails(model, threshold, sample)
    out["best_case_is_proof"] = obeys_rules(model)
    out["late_90"] = sample["late_90"].to_numpy()
    return out.rename_axis("applicant")


def covered_at(model, threshold: float, sample: pd.DataFrame, steps: int) -> np.ndarray:
    """One True or False per applicant: does any point on a grid with this many values per
    feature clear the bar. Coverage and nothing else, so no option is sharpened or scored."""
    return np.array([clears_bar(p_default(model, grid(sample.loc[[index]], steps)), threshold).any()
                     for index in sample.index])


# ---------------------------------------------------------------------------
# Tables. Each takes the rows audit() made, with a comparison and a model column added
# ---------------------------------------------------------------------------

def share(count, total) -> str:
    return f"{int(count)} ({count / total:.1%})"


def by_model(results: pd.DataFrame):
    """Each comparison and model in the order they were run."""
    return results.groupby(["comparison", "model"], sort=False)


def label(comparison: str, model: str) -> dict:
    return {"comparison": comparison, "model": MODEL_NAMES[model]}


def samples_table(results: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {**label(comparison, model), "cutoff": f"{group['cutoff'].iloc[0]:.4f}",
         "test applicants every model rejects": f"{group['rejected_by_all'].iloc[0]:,}", "sampled": len(group)}
        for (comparison, model), group in by_model(results)
    ])


def coverage_table(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (comparison, model), group in by_model(results):
        random, exhaustive = group["random_covered"], group["grid_covered"]
        rows.append({
            **label(comparison, model),
            "random search": share(random.sum(), len(group)),
            "grid search": share(exhaustive.sum(), len(group)),
            "found only by the grid": int((exhaustive & ~random).sum()),
            "found only by the random search": int((random & ~exhaustive).sum()),
        })
    return pd.DataFrame(rows)


def best_case_table(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (comparison, model), group in by_model(results):
        fails = group["best_case_fails"]
        rows.append({
            **label(comparison, model),
            "best case fails": int(fails.sum()),
            "of those, the grid finds a suggestion": int((fails & group["grid_covered"]).sum()),
            "of those, the random search finds one": int((fails & group["random_covered"]).sum()),
        })
    return pd.DataFrame(rows)


def proof_table(results: pd.DataFrame) -> pd.DataFrame:
    """For models where a failing best case is a proof, every applicant falls in one of three groups."""
    rows = []
    for (comparison, model), group in by_model(results[results["best_case_is_proof"]]):
        proven = group["best_case_fails"]
        rows.append({
            **label(comparison, model),
            "sampled": len(group),
            "proven to have no suggestion": int(proven.sum()),
            "found by the random search": int(group["random_covered"].sum()),
            "missed by the random search": int((~proven & ~group["random_covered"]).sum()),
            "grid agrees with the proof": "yes" if (group["grid_covered"] == ~proven).all() else "no",
        })
    return pd.DataFrame(rows)


def closest_table(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (comparison, model), group in by_model(results):
        both = group[group["random_covered"] & group["grid_covered"]]
        behind = both["grid_distance"] - both["random_distance"]  # above zero: the random search was closer
        rows.append({
            **label(comparison, model),
            "both found one": len(both),
            "grid closer": int((behind < -SAME).sum()),
            "same": int((behind.abs() <= SAME).sum()),
            "random search closer": int((behind > SAME).sum()),
            "largest gap": f"{behind.max():.2f}" if (behind > SAME).any() else "",
            **{f"with {why}": int((both["random_closer_with"] == why).sum()) for why in (UNROUNDED, BETWEEN, ON_GRID)},
        })
    return pd.DataFrame(rows)


def effort_summary(rows: pd.DataFrame) -> dict:
    """How demanding the easiest option is across a group of covered applicants."""
    if rows.empty:
        return {"applicants": 0, "median lowest effort": "", "asked to cut debt payments 90%+": ""}
    return {
        "applicants": len(rows),
        "median lowest effort": f"{rows['lowest_effort'].median():.2f}",
        "asked to cut debt payments 90%+": f"{(rows['easiest_debt_cut'] >= NEAR_TOTAL_CUT).mean():.1%}",
    }


def missed_table(results: pd.DataFrame) -> pd.DataFrame:
    """The easiest option on the grid, for applicants the random search covered and for
    those it missed."""
    rows = []
    for (comparison, model), group in by_model(results):
        found = group[group["grid_covered"]]
        for found_by, part in (("both searches", found[found["random_covered"]]),
                               ("only the grid", found[~found["random_covered"]])):
            rows.append({**label(comparison, model), "found by": found_by, **effort_summary(part)})
    return pd.DataFrame(rows)


def ranking_table(results: pd.DataFrame) -> pd.DataFrame:
    """For applicants with two or more options on the grid: is the easiest one also the closest?"""
    def row(names: dict, group: pd.DataFrame) -> dict:
        choice = group[group["options_found"] >= 2]
        differ = int((~choice["easiest_is_closest"].astype(bool)).sum())
        return {**names, "applicants with 2+ options": len(choice), "easiest is not the closest": differ,
                "share": f"{differ / len(choice):.1%}" if len(choice) else ""}

    rows = []
    for comparison, run in results.groupby("comparison", sort=False):
        rows += [row(label(comparison, model), group) for model, group in run.groupby("model", sort=False)]
        if run["model"].nunique() > 2:  # the published figure pools the models of the main comparison
            rows.append(row({"comparison": comparison, "model": "All models"}, run))
    return pd.DataFrame(rows)


def history_table(results: pd.DataFrame) -> pd.DataFrame:
    """Average number of payments 90 or more days late, with and without a suggestion."""
    rows = []
    for (comparison, model), group in by_model(results):
        row = label(comparison, model)
        for search in ("random", "grid"):
            covered = group[f"{search}_covered"]
            for who, late in (("no suggestion", group.loc[~covered, "late_90"]),
                              ("a suggestion", group.loc[covered, "late_90"])):
                row[f"{search} search: {who}"] = f"{late.mean():.2f}" if len(late) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def gain_interval(plain: np.ndarray, rules: np.ndarray, resamples: int = RESAMPLES) -> tuple[float, float]:
    """95% bootstrap interval for the coverage of rules minus the coverage of plain. Both
    arrays say, for the same applicants in the same order, who is covered."""
    rng = np.random.default_rng(SEED)
    gains = []
    for _ in range(resamples):
        pick = rng.integers(0, len(plain), len(plain))
        gains.append(rules[pick].mean() - plain[pick].mean())
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(low), float(high)


def rules_pairs(results: pd.DataFrame):
    """Each comparison of plain XGBoost against the version with rules, as two frames that
    hold the same applicants in the same order."""
    for comparison, run in results.groupby("comparison", sort=False):
        if set(run["model"]) == {PLAIN, RULES}:
            plain, rules = run[run["model"] == PLAIN], run[run["model"] == RULES]
            assert plain.index.equals(rules.index)
            yield comparison, plain, rules


def gain_table(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for comparison, plain, rules in rules_pairs(results):
        for search in ("random", "grid"):
            without, with_rules = plain[f"{search}_covered"].to_numpy(), rules[f"{search}_covered"].to_numpy()
            interval = ""  # the random search already has a published one in rules_analysis.md
            if search == "grid":
                low, high = gain_interval(without, with_rules)
                interval = f"{low * 100:.1f} to {high * 100:.1f}"
            rows.append({
                "comparison": comparison,
                "search": search,
                MODEL_NAMES[PLAIN]: f"{without.mean():.1%}",
                MODEL_NAMES[RULES]: f"{with_rules.mean():.1%}",
                "gain in points": f"{(with_rules.mean() - without.mean()) * 100:.1f}",
                "95% interval": interval,
            })
    return pd.DataFrame(rows)


def newly_covered_table(results: pd.DataFrame) -> pd.DataFrame:
    """Who the rules add under the grid search and how demanding their easiest option is."""
    columns = {}
    for comparison, plain, rules in rules_pairs(results):
        both = plain["grid_covered"] & rules["grid_covered"]
        only_rules = rules["grid_covered"] & ~plain["grid_covered"]
        only_plain = plain["grid_covered"] & ~rules["grid_covered"]
        easy = {"by both, plain": effort_summary(plain[both]), "by both, with rules": effort_summary(rules[both]),
                "only with rules": effort_summary(rules[only_rules])}
        columns[comparison] = {
            "Covered by both": int(both.sum()),
            "Covered only with rules": int(only_rules.sum()),
            "Covered only by plain": int(only_plain.sum()),
            **{f"Median lowest effort: covered {who}": summary["median lowest effort"]
               for who, summary in easy.items()},
            **{f"Asked to cut debt payments 90%+: covered {who}": summary["asked to cut debt payments 90%+"]
               for who, summary in easy.items() if who != "by both, plain"},
        }
    return pd.DataFrame(columns).rename_axis("measure").reset_index()


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def resolution_table(counts: list) -> pd.DataFrame:
    """`counts` has one entry per comparison and model: its two names, how many applicants
    were sampled and how many are covered at each number of values per feature."""
    return pd.DataFrame([
        {**label(comparison, model), **{f"{steps} values": share(covered, total) for steps, covered in at.items()}}
        for comparison, model, total, at in counts
    ])


def markdown(frame: pd.DataFrame) -> str:
    """A table in markdown with every cell written exactly as it was given. Columns that
    hold numbers are right aligned."""
    cells = frame.astype(str)
    align = ["right" if cells[column].str.match(r"^(\d.*)?$").all() else "left" for column in cells]
    return cells.to_markdown(index=False, disable_numparse=True, colalign=align)


def report(results: pd.DataFrame, resolution: pd.DataFrame, steps: int) -> str:
    """reports/search_audit.md as text."""
    return "\n\n".join([
        "# Search audit",

        "The recourse numbers in `recourse_summary*.md` are what the random search found. A random search can "
        "miss a suggestion that exists, so this audit runs the exhaustive grid search in `src/search.py` on the "
        "same applicants and compares the two. Made by `python -m src.search_audit`.",

        "- Each comparison uses the applicants its published run sampled. Every count and share below is out of "
        "all of them, whether or not a search found anything.\n"
        "- Random search results are read from `recourse_suggestions*.csv`, the files `src.recourse` saved.\n"
        f"- The grid tries {steps} values per feature, so one step is {1 / (steps - 1):.1%} of the range a feature "
        "may move over. A region of approval narrower than one step can slip between two grid points. Grid "
        "coverage is therefore a floor for the models without rules. The last section shows how far it moves "
        "on coarser and finer grids.\n"
        "- For the model with rules, coverage is exact at any resolution. Its best case is always a grid point "
        "and a failing best case proves that nothing else clears the bar.",

        markdown(samples_table(results)),

        "## Coverage",
        "Applicants with at least one suggestion that flips the decision.",
        markdown(coverage_table(results)),

        "## Best case check",
        "The best case moves every feature a suggestion may change as far as it may go. For the model with "
        "rules, a best case that still misses the bar proves no suggestion exists, so both right hand columns "
        "have to be 0 for it. For the other models the check proves nothing and the right hand columns count "
        "the applicants who show it.",
        markdown(best_case_table(results)),
        "Under the model with rules every applicant is in exactly one of three groups.",
        markdown(proof_table(results)),

        "## Closest suggestion",
        "For applicants both searches cover: which search found the closer suggestion. Distance is the one in "
        "`recourse_summary*.md`. The last three columns split the cases where the random search was closer by "
        "what its suggestion holds. An unrounded value is a last resort the random search keeps when rounding "
        "breaks the flip, such as 7.6% utilization. A value between two grid values is rounded but falls "
        "between two neighbouring values the grid tries. A suggestion made only of grid values cannot be "
        "closer, so the last column has to be 0.",
        markdown(closest_table(results)),

        "## How demanding the missed suggestions are",
        "A suggestion existing does not make it realistic. This table takes each covered applicant's lowest "
        "effort option on the grid and splits applicants by whether the random search had found anything for "
        "them. Effort is the score in `src/effort.py` with its hand set weights. The lowest effort is taken "
        "over every option the grid found, not over the three an app would show.",
        markdown(missed_table(results)),

        "## Effort against distance",
        "For applicants with two or more options on the grid: is any option both the closest and the easiest? "
        "`effort_vs_distance.md` asks the same question of the up to three suggestions the random search "
        "returned. Here both are taken over every option the grid found.",
        markdown(ranking_table(results)),

        "## Payment history",
        "Average number of payments 90 or more days late, for applicants with and without a suggestion under "
        "each search.",
        markdown(history_table(results)),

        "## Rules experiment",
        "Coverage of XGBoost with and without the monotonic rules, on applicants both versions reject. The "
        f"interval comes from resampling those applicants {RESAMPLES:,} times. The random search's interval is in "
        "`rules_analysis.md`. Own cutoffs flatter the version with rules, because its cutoff is more lenient.",
        markdown(gain_table(results)),
        "Who the rules add under the grid search and how demanding their easiest option is. `rules_analysis.md` "
        "takes the easiest of the up to three suggestions the random search returned. Here it is the easiest "
        "of every option the grid found, so the two sets of effort numbers are not like for like.",
        markdown(newly_covered_table(results)),

        "## Resolution",
        "Grid coverage for the models without rules at different numbers of values per feature. A finer grid "
        "does not always contain every point of a coarser one, so a count can dip as well as rise. The model "
        "with rules is left out because its coverage does not depend on the grid.",
        markdown(resolution),
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="values the grid tries per feature. Any number but the default writes to files "
                             "of its own, so the main report is not replaced")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps has to be 2 or more")
    started = time.time()

    _, val, test, _, _ = prepare()
    meta = load_meta()
    X = test[FEATURES]

    parts, counts = [], []
    for comparison, (names, tag, same_approval_rate) in COMPARISONS.items():
        models = {name: load_model(name) for name in names}
        thresholds = cutoffs(models, meta, val, same_approval_rate)
        rejected_by_all, sample = sampled(models, thresholds, X, SAMPLED)
        suggestions = saved_suggestions(tag, models, sample)
        print(f"{comparison}: {rejected_by_all:,} test applicants rejected by all {len(models)} models, "
              f"using {len(sample):,}")
        for name, model in models.items():
            found = audit(model, thresholds[name], meta, sample, random_search(suggestions, name, sample.index),
                          args.steps)
            parts.append(found.assign(comparison=comparison, model=name, cutoff=thresholds[name],
                                      rejected_by_all=rejected_by_all))
            if not obeys_rules(model):
                at = {steps: covered_at(model, thresholds[name], sample, steps).sum() for steps in RESOLUTIONS}
                counts.append((comparison, name, len(sample), at))
            print(f"  done: {name} ({(time.time() - started) / 60:.1f} minutes in)")

    results = pd.concat(parts)
    suffix = "" if args.steps == STEPS else f"_{args.steps}_steps"
    REPORTS_DIR.mkdir(exist_ok=True)
    # One row per applicant, so this file holds values taken from rows of the Kaggle data. It stays out of the repo
    results.to_csv(REPORTS_DIR / f"search_audit_applicants{suffix}.csv")
    (REPORTS_DIR / f"search_audit{suffix}.md").write_text(report(results, resolution_table(counts), args.steps))
    print("\n" + coverage_table(results).to_string(index=False))
    print("\n" + gain_table(results).to_string(index=False))
    print(f"\nWrote reports/search_audit{suffix}.md")


if __name__ == "__main__":
    main()
