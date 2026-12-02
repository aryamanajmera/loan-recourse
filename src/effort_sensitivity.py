"""How much does the effort against distance result depend on the weights I picked?

The effort score uses three weights chosen by judgment (utilization 1, debt payments 2,
income 3). This script tries every combination of 1, 2 and 3 for the three weights and
recomputes how often the lowest effort option differs from the closest one.

Run from the project root after src.recourse:  python -m src.effort_sensitivity
"""
from itertools import product
from math import gcd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import ACTIONABLE, REPORTS_DIR
from .effort import WEIGHTS, effort_score

FEATURES = list(ACTIONABLE)
SHORT = {"revolving_utilization": "utilization", "monthly_debt": "debt", "monthly_income": "income"}


def weightings() -> list[dict]:
    """Every combination of 1, 2 and 3. (2, 2, 2) ranks options exactly like (1, 1, 1), so repeats are dropped."""
    seen, out = set(), []
    for combo in product([1, 2, 3], repeat=len(FEATURES)):
        divisor = gcd(*combo)
        reduced = tuple(value // divisor for value in combo)
        if reduced not in seen:
            seen.add(reduced)
            out.append(dict(zip(FEATURES, reduced)))
    return out


def disagreement(refined: pd.DataFrame, weights: dict) -> tuple[int, int]:
    """(cases where the easiest option is not the closest, cases with two or more options)."""
    effort = [
        effort_score({f: row[f"{f}_before"] for f in FEATURES}, {f: row[f] for f in FEATURES}, {}, weights)
        for _, row in refined.iterrows()
    ]
    scored = refined.assign(effort=effort)
    differ = choices = 0
    for _, group in scored.groupby(["model", "applicant"]):
        if len(group) < 2:
            continue
        choices += 1
        differ += int(group["distance"].idxmin() != group["effort"].idxmin())
    return differ, choices


def main():
    suggestions = pd.read_csv(REPORTS_DIR / "recourse_suggestions.csv")
    refined = suggestions[(suggestions["stage"] == "refined") & suggestions["valid"]]

    rows = []
    for weights in weightings():
        differ, choices = disagreement(refined, weights)
        rows.append({
            **{SHORT[f]: weights[f] for f in FEATURES},
            "rankings_disagree": differ,
            "cases_with_a_choice": choices,
            "share_disagree": differ / choices,
            "chosen": "yes" if weights == WEIGHTS else "",
        })
    table = pd.DataFrame(rows).sort_values("share_disagree").reset_index(drop=True)
    share = table["share_disagree"]
    chosen = table.loc[table["chosen"] == "yes", "share_disagree"].iloc[0]

    summary = pd.DataFrame([
        ("Weightings tried", str(len(table))),
        ("My weights (1, 2, 3)", f"{chosen:.1%}"),
        ("Equal weights (1, 1, 1)", f"{table[(table[list(SHORT.values())] == 1).all(axis=1)]['share_disagree'].iloc[0]:.1%}"),
        ("Lowest", f"{share.min():.1%}"),
        ("Median", f"{share.median():.1%}"),
        ("Highest", f"{share.max():.1%}"),
        ("Weightings where they disagree in over half the cases", f"{(share > 0.5).sum()} of {len(table)}"),
    ], columns=["measure", "value"])

    (REPORTS_DIR / "effort_sensitivity.md").write_text(
        summary.to_markdown(index=False) + "\n\n" + table.round(3).to_markdown(index=False) + "\n"
    )

    # One bar per weighting, sorted, with the weights I chose picked out
    labels = [f"{r.utilization}, {r.debt}, {r.income}" for r in table.itertuples()]
    colors = ["#c0392b" if flag == "yes" else "#9aa5b1" for flag in table["chosen"]]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(labels, share * 100, color=colors)
    ax.axhline(50, color="grey", linestyle="--", linewidth=1)
    ax.set(ylabel="Easiest option is not the closest (%)", ylim=(0, 100),
           xlabel="Weights for utilization, debt payments, income. My choice in red",
           title="How often the easiest option is not the closest, by weighting")
    ax.tick_params(axis="x", labelrotation=60, labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "figures" / "effort_sensitivity.png", dpi=160)
    plt.close(fig)

    print(summary.to_string(index=False) + "\n")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
