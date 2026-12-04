"""What an applicant is shown out of everything the grid search finds.

search.options() returns every option the grid finds for a rejected applicant, often a
dozen or more. search.suggest() shows at most three of them: the closest, the easiest and
the closest of the rest that is different advice. This script runs that on the applicants
of the three published comparisons, the same 500 per comparison as src.search_audit, and
writes reports/search_summary.md: how many suggestions an applicant sees, what they ask for
and how often the closest option and the easiest option are two different ones.

Run from the project root:  python -m src.search_summary     # a few minutes
"""
import argparse
import time

import pandas as pd

from .best_case import clears_bar
from .config import FEATURES, REPORTS_DIR
from .data import prepare
from .recourse import ACTIONABLE_FEATURES, load_meta, load_model, score
from .search import SAME, STEPS, extra_steps, options, pick_distinct, shortlist
from .search_audit import COMPARISONS, SAMPLED, by_model, cutoffs, label, markdown, sampled, share

SHOWN = 3  # suggestions an applicant is shown at most, as in the app


# ---------------------------------------------------------------------------
# One applicant
# ---------------------------------------------------------------------------

def look(model, threshold: float, meta: dict, applicant: pd.DataFrame, steps: int = STEPS) -> tuple[dict, pd.DataFrame]:
    """What one rejected applicant (a one row frame) is shown. Returns a few facts about the
    applicant and the suggestions themselves, closest first. The suggestions are the rows
    search.suggest returns."""
    x = applicant.iloc[0]
    pool = score(model, threshold, meta, x, options(model, threshold, meta, applicant, steps))
    change = (pool[ACTIONABLE_FEATURES] - x[ACTIONABLE_FEATURES].astype(float)).abs().to_numpy()
    distance, effort = pool["distance"].to_numpy(), pool["effort"].to_numpy()
    cards = pool.iloc[shortlist(change, distance, effort, SHOWN)].reset_index(drop=True)
    cards["clears_bar"] = clears_bar(cards["p_default"].to_numpy(), threshold)
    facts = {
        "options_found": len(pool),
        "shown": len(cards),
        "one_feature_fix": bool((cards["features_changed"] == 1).any()),
        "two_different": False,
        "extra_steps": False,
        "missing_from_walk": False,
    }
    if len(pool) >= 2:
        easiest = effort <= effort.min() + SAME
        # is the closest option not the easiest one? Asked the way src.search_audit asks it
        facts["two_different"] = not bool(((distance <= distance.min() + SAME) & easiest).any())
        if facts["two_different"]:
            first, second = shortlist(change, distance, effort, 2)  # the closest and the easiest
            longer = extra_steps(change[[first, second]])
            facts["extra_steps"] = bool(longer[0, 1] or longer[1, 0])
        # the rule of the random search: the three closest options that differ
        facts["missing_from_walk"] = not bool(easiest[pick_distinct(change, SHOWN)].any())
    return facts, cards


def look_at_everyone(model, threshold: float, meta: dict, sample: pd.DataFrame,
                     steps: int = STEPS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """look() for every sampled applicant under one model. Returns one row per applicant
    and one row per suggestion shown."""
    facts, cards = [], []
    for index in sample.index:
        about, shown = look(model, threshold, meta, sample.loc[[index]], steps)
        facts.append(about)
        cards.append(shown.assign(applicant=index))
    people = pd.DataFrame(facts, index=sample.index).rename_axis("applicant")
    return people, pd.concat(cards, ignore_index=True)


# ---------------------------------------------------------------------------
# Tables. `people` has a row per applicant and `cards` a row per suggestion shown, both
# with a comparison and a model column added
# ---------------------------------------------------------------------------

def shown_table(people: pd.DataFrame, cards: pd.DataFrame) -> pd.DataFrame:
    """The columns of recourse_summary*.md, for the suggestions the grid search shows."""
    shown = {key: group for key, group in by_model(cards)}
    rows = []
    for (comparison, model), group in by_model(people):
        mine = shown.get((comparison, model), cards.iloc[0:0])
        rows.append({
            **label(comparison, model),
            "applicants with a suggestion": share((group["shown"] > 0).sum(), len(group)),
            "suggestions per applicant": f"{len(mine) / len(group):.2f}",
            "suggestions that clear the bar": f"{mine['clears_bar'].mean():.1%}" if len(mine) else "",
            "mean features changed": f"{mine['features_changed'].mean():.2f}" if len(mine) else "",
            "median distance": f"{mine['distance'].median():.2f}" if len(mine) else "",
            "applicants with a one feature fix": share(group["one_feature_fix"].sum(), len(group)),
        })
    return pd.DataFrame(rows)


def count_table(people: pd.DataFrame) -> pd.DataFrame:
    """How many applicants see no suggestion, one, two and so on."""
    names = ["none", "one", "two", "three"]
    return pd.DataFrame([
        {**label(comparison, model), "sampled": len(group),
         **{names[shown] if shown < len(names) else str(shown): int((group["shown"] == shown).sum())
            for shown in range(SHOWN + 1)}}
        for (comparison, model), group in by_model(people)
    ])


def closest_and_easiest_table(people: pd.DataFrame) -> pd.DataFrame:
    """For applicants with two or more options on the grid: are the closest and the easiest
    two different options and would the rule of the random search have shown the easiest?"""
    rows = []
    for (comparison, model), group in by_model(people):
        choice = group[group["options_found"] >= 2]
        different = choice[choice["two_different"]]
        rows.append({
            **label(comparison, model),
            "applicants with 2+ options": len(choice),
            "one option is both": len(choice) - len(different),
            "two different options": len(different),
            "of those, one is the other with extra steps": int(different["extra_steps"].sum()),
            "easiest missing from the three closest that differ":
                share(choice["missing_from_walk"].sum(), len(choice)) if len(choice) else "",
        })
    return pd.DataFrame(rows)


def report(people: pd.DataFrame, cards: pd.DataFrame, steps: int) -> str:
    return "\n\n".join([
        "# What the grid search shows",
        "The grid search finds every option for a rejected applicant, often a dozen or more. An applicant is "
        f"shown at most {SHOWN} of them, picked by `shortlist()` in `src/search.py`: the closest option, the "
        "easiest option by the effort score in `src/effort.py` and then the closest of the rest that is "
        "different advice from those. This report describes what that puts in front of the applicants of the "
        "three published comparisons, the same applicants as in `search_audit.md`. Shares are out of everyone "
        "sampled unless a table says otherwise.",
        f"Made by `python -m src.search_summary` with {steps} values per feature.",
        "Read every number here with these limits in mind:\n"
        "- Which option is the easiest depends on the effort weights, which are a judgment call.\n"
        f"- For the models without rules the options are the ones a grid of {steps} values per feature finds. "
        "A finer grid can find more.\n"
        "- Two options count as the same advice when they change the same features or when one is the other "
        "with extra steps: it changes more features without asking for at least 20% less on any feature the "
        "other changes. The 20% is a judgment call as well.\n"
        "- The closest and the easiest are both shown even when they are the same advice. The last table "
        "counts how often one is the other with extra steps.",

        "## What is shown",
        "The columns are those of `recourse_summary*.md`, which describe the up to three suggestions the "
        "random search returned. The two are not like for like. The random search kept the three closest "
        "suggestions that differ and found a suggestion for fewer applicants. The bar is the one the search "
        "is held to: risk below the cutoff minus the safety margin.",
        markdown(shown_table(people, cards)),

        "## How many suggestions an applicant sees",
        markdown(count_table(people)),

        "## The closest and the easiest",
        "For applicants with two or more options on the grid. \"Two different options\" is the same count as "
        "\"easiest is not the closest\" in `search_audit.md`. The last column is the reason the shortlist "
        "does not simply take the three closest options that differ, which is how the random search picks. "
        "That rule is `pick_distinct()` in `src/search.py` and it would leave the easiest option off the "
        "list this often.",
        markdown(closest_and_easiest_table(people)),
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS,
                        help="values the grid tries per feature. Any number but the default writes to a file "
                             "of its own, so the main report is not replaced")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps has to be 2 or more")
    started = time.time()

    _, val, test, _, _ = prepare()
    meta = load_meta()
    X = test[FEATURES]

    everyone, everything = [], []
    for comparison, (names, _, same_approval_rate) in COMPARISONS.items():
        models = {name: load_model(name) for name in names}
        thresholds = cutoffs(models, meta, val, same_approval_rate)
        rejected_by_all, sample = sampled(models, thresholds, X, SAMPLED)
        print(f"{comparison}: {rejected_by_all:,} test applicants rejected by all {len(models)} models, "
              f"using {len(sample):,}")
        for name, model in models.items():
            people, cards = look_at_everyone(model, thresholds[name], meta, sample, args.steps)
            everyone.append(people.assign(comparison=comparison, model=name))
            everything.append(cards.assign(comparison=comparison, model=name))
            print(f"  done: {name} ({(time.time() - started) / 60:.1f} minutes in)")

    people, cards = pd.concat(everyone), pd.concat(everything, ignore_index=True)
    suffix = "" if args.steps == STEPS else f"_{args.steps}_steps"
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"search_summary{suffix}.md").write_text(report(people, cards, args.steps))
    print("\n" + shown_table(people, cards).to_string(index=False))
    print("\n" + closest_and_easiest_table(people).to_string(index=False))
    print(f"\nWrote reports/search_summary{suffix}.md")


if __name__ == "__main__":
    main()
