"""A closer look at the monotonic rules experiment.

Three questions the headline numbers leave open:
  1. Is the accuracy gap between the two XGBoost versions real or noise?
  2. Is the coverage gain real or noise?
  3. How demanding are the suggestions, for people both versions cover and for
     people only the version with rules covers?

Run from the project root, after the same approval rate comparison:
  python -m src.recourse --models gradient_boosting gradient_boosting_monotone --tag monotone_matched --same-approval-rate
  python -m src.rules_analysis
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import REPORTS_DIR, SEED, TARGET
from .data import prepare
from .recourse import load_model, p_default

PLAIN, RULES = "gradient_boosting", "gradient_boosting_monotone"
RESAMPLES = 2000


def interval(values) -> str:
    low, high = np.percentile(values, [2.5, 97.5])
    return f"{low:.4f} to {high:.4f}"


def main():
    rng = np.random.default_rng(SEED)
    rows = []

    # 1. Accuracy: resample the test set and see how much the gap moves
    _, _, test, _, _ = prepare()
    y = test[TARGET].to_numpy()
    risk = {name: p_default(load_model(name), test) for name in (PLAIN, RULES)}
    gaps = []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(y), len(y))
        gaps.append(roc_auc_score(y[pick], risk[RULES][pick]) - roc_auc_score(y[pick], risk[PLAIN][pick]))
    gap = roc_auc_score(y, risk[RULES]) - roc_auc_score(y, risk[PLAIN])
    rows.append(("ROC AUC, rules minus plain", f"{gap:.4f}", f"95% interval {interval(gaps)}"))
    rows.append(("Resamples where rules scores higher", f"{np.mean(np.array(gaps) > 0):.1%}", "50% would be a coin flip"))

    # 2. Coverage at the same approval rate, on the same applicants
    sampled = pd.read_csv(REPORTS_DIR / "recourse_sample_monotone_matched.csv")["applicant"]
    suggestions = pd.read_csv(REPORTS_DIR / "recourse_suggestions_monotone_matched.csv")
    refined = suggestions[(suggestions["stage"] == "refined") & suggestions["valid"]]
    covered = {name: sampled.isin(refined.loc[refined["model"] == name, "applicant"]).to_numpy() for name in (PLAIN, RULES)}
    gains = []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(sampled), len(sampled))
        gains.append(covered[RULES][pick].mean() - covered[PLAIN][pick].mean())
    rows.append(("Coverage, plain", f"{covered[PLAIN].mean():.1%}", f"of {len(sampled)} applicants both reject"))
    rows.append(("Coverage, rules", f"{covered[RULES].mean():.1%}", ""))
    rows.append(("Coverage gain", f"{covered[RULES].mean() - covered[PLAIN].mean():.1%}", f"95% interval {interval(gains)}"))

    # 3. How demanding are the suggestions?
    both = sampled[covered[PLAIN] & covered[RULES]]
    only_rules = sampled[covered[RULES] & ~covered[PLAIN]]
    only_plain = sampled[covered[PLAIN] & ~covered[RULES]]
    rows.append(("Covered by both", str(len(both)), ""))
    rows.append(("Covered only with rules", str(len(only_rules)), ""))
    rows.append(("Covered only by plain", str(len(only_plain)), ""))

    def easiest(model, applicants):
        """Each applicant's lowest effort suggestion under one model."""
        group = refined[(refined["model"] == model) & refined["applicant"].isin(applicants)]
        return group.sort_values("effort").groupby("applicant").head(1)

    def near_total_debt_cut(frame):
        """Share asked to cut monthly debt payments by 90% or more."""
        before = frame["monthly_debt_before"].replace(0, np.nan)
        return ((1 - frame["monthly_debt"] / before) >= 0.9).mean()

    plain_both, rules_both, rules_new = easiest(PLAIN, both), easiest(RULES, both), easiest(RULES, only_rules)
    rows.append(("Easiest option, median effort: covered by both, plain", f"{plain_both['effort'].median():.2f}", ""))
    rows.append(("Easiest option, median effort: covered by both, rules", f"{rules_both['effort'].median():.2f}", ""))
    rows.append(("Easiest option, median effort: covered only with rules", f"{rules_new['effort'].median():.2f}", ""))
    rows.append(("Asked to cut debt payments 90%+: covered by both, rules", f"{near_total_debt_cut(rules_both):.1%}", ""))
    rows.append(("Asked to cut debt payments 90%+: covered only with rules", f"{near_total_debt_cut(rules_new):.1%}", ""))

    table = pd.DataFrame(rows, columns=["measure", "value", "note"])
    (REPORTS_DIR / "rules_analysis.md").write_text(table.to_markdown(index=False) + "\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
