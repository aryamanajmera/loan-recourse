"""Does ranking suggestions by effort pick a different option than ranking by distance?

Looks at every applicant who got two or more suggestions and compares the option
with the lowest distance against the option with the lowest effort.

Run from the project root after src.recourse:  python -m src.compare_rankings
"""
import pandas as pd

from .config import MODEL_NAMES, REPORTS_DIR


def main():
    suggestions = pd.read_csv(REPORTS_DIR / "recourse_suggestions.csv")
    refined = suggestions[(suggestions["stage"] == "refined") & suggestions["valid"]]
    if refined["effort"].isna().all():
        raise SystemExit("No effort scores found. Implement src/effort.py and rerun src.recourse first.")

    rows = []
    for model, group in refined.groupby("model", sort=False):
        by_applicant = group.groupby("applicant")
        has_choice = by_applicant.size() >= 2  # a ranking only matters when there is more than one option
        closest = group.loc[by_applicant["distance"].idxmin()].set_index("applicant")["rank"]
        easiest = group.loc[by_applicant["effort"].idxmin()].set_index("applicant")["rank"]
        differ = (closest != easiest)[has_choice]
        rows.append({
            "model": MODEL_NAMES[model],
            "applicants_with_a_choice": int(has_choice.sum()),
            "rankings_disagree": int(differ.sum()),
            "share_disagree": differ.mean(),
        })
    table = pd.DataFrame(rows)
    total = table[["applicants_with_a_choice", "rankings_disagree"]].sum()
    table.loc[len(table)] = ["All models", total["applicants_with_a_choice"], total["rankings_disagree"],
                             total["rankings_disagree"] / total["applicants_with_a_choice"]]

    (REPORTS_DIR / "effort_vs_distance.md").write_text(table.round(3).to_markdown(index=False) + "\n")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
