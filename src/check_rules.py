"""Does each model obey the common sense rules in config.MONOTONE_RULES?

For a sample of test applicants, change one feature at a time across its range while
holding everything else fixed, and look for places where the predicted risk moves the
wrong way. For example risk going UP when income goes up.

Run from the project root:  python -m src.check_rules
"""
import numpy as np
import pandas as pd

from .config import FEATURES, MODEL_NAMES, REPORTS_DIR, SEED
from .data import prepare
from .recourse import load_model, p_default

# feature -> (values to sweep, +1 if risk should never fall as the feature rises, -1 if it should never rise)
SWEEPS = {
    "revolving_utilization": (np.linspace(0, 2, 41), 1),
    "monthly_debt": (np.linspace(0, 8000, 41), 1),
    "monthly_income": (np.linspace(0, 20000, 41), -1),
}
MATERIAL = 0.01  # a wrong way move of at least one percentage point of risk


def wrong_way_moves(model, applicants: pd.DataFrame, feature: str) -> np.ndarray:
    """Largest wrong way move in predicted risk for each applicant as `feature` is swept."""
    grid, direction = SWEEPS[feature]
    swept = applicants.loc[applicants.index.repeat(len(grid))].copy()
    swept[feature] = np.tile(grid, len(applicants))
    risk = p_default(model, swept).reshape(len(applicants), len(grid))
    steps = np.diff(risk, axis=1) * direction   # negative = moved the wrong way
    return np.clip(-steps, 0, None).max(axis=1)


def main(n: int = 300):
    _, _, test, _, _ = prepare()
    applicants = test[FEATURES].sample(n, random_state=SEED)
    rows = []
    for name, label in MODEL_NAMES.items():
        model = load_model(name)
        for feature in SWEEPS:
            worst = wrong_way_moves(model, applicants, feature)
            rows.append({
                "model": label,
                "feature": feature,
                "applicants_with_any_wrong_way_move": int((worst > 1e-9).sum()),
                "applicants_with_a_material_one": int((worst >= MATERIAL).sum()),
                "largest_wrong_way_move": float(worst.max()),
            })
    table = pd.DataFrame(rows)
    (REPORTS_DIR / "rule_check.md").write_text(table.round(4).to_markdown(index=False) + "\n")
    print(f"{n} test applicants, one feature swept at a time\n")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
