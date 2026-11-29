"""Paths, column names and the rules for what a recourse suggestion may change."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cs-training.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SEED = 42

TARGET = "default"  # 1 = the borrower went 90+ days past due within two years

# Kaggle column name -> name used in this project
RENAME = {
    "SeriousDlqin2yrs": "default",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

LATE_FEATURES = ["late_30_59", "late_60_89", "late_90"]

# The ten columns every model takes as input. debt_ratio is replaced by
# monthly_debt during cleaning (see data.clean for why).
FEATURES = [
    "revolving_utilization",
    "monthly_income",
    "monthly_debt",
    "open_credit_lines",
    "real_estate_loans",
    "age",
    "dependents",
    *LATE_FEATURES,
]
INTEGER_FEATURES = ["open_credit_lines", "real_estate_loans", "age", "dependents", *LATE_FEATURES]
UTILIZATION_CAP = 2.0  # above 1 means over the credit limit; far above that is a data error

# ---------------------------------------------------------------------------
# Recourse rules
# ---------------------------------------------------------------------------
# Which features a suggestion may change and in which direction. Anything not
# listed is locked. Age and dependents are not something a person acts on to
# get a loan. Late payment counts are history, so only time changes them.
ACTIONABLE = {
    "revolving_utilization": "down",  # pay down card balances
    "monthly_debt": "down",           # pay off or refinance debt
    "monthly_income": "up",           # earn more
}
MAX_INCREASE = 0.5  # an "up" feature may rise by at most 50% of its current value

# A suggestion must bring the risk at least half a percentage point below the
# cutoff, so it doesn't sit right on the line.
SAFETY_MARGIN = 0.005

# An extra suggestion is only shown if it asks for at least 20% less change on
# some feature than each suggestion already shown. Otherwise it is the same
# advice with extra steps.
MIN_SAVING = 0.2

# Rounding applied to suggested values so they read like advice, not floats
ROUND_TO = {"revolving_utilization": 0.01, "monthly_debt": 10, "monthly_income": 10}

MODEL_NAMES = {
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting (XGBoost)",
    "neural_network": "Neural network (MLP)",
    "gradient_boosting_monotone": "XGBoost with monotonic rules",
}
# The three models in the main comparison. The monotonic one is a follow up experiment.
BASE_MODELS = ["logistic_regression", "gradient_boosting", "neural_network"]

# Rules the monotonic model has to obey, written against the features the model
# sees after src/features.py.  +1 = risk may only rise as this feature rises,
# -1 = risk may only fall. Features not listed are left free.
MONOTONE_RULES = {
    "revolving_utilization": 1,   # more of the credit limit used never looks safer
    "monthly_debt": 1,            # more debt to service never looks safer
    "debt_to_income": 1,
    "late_30_59": 1,              # more late payments never look safer
    "late_60_89": 1,
    "late_90": 1,
    "total_late": 1,
    "ever_late": 1,
    "monthly_income": -1,         # more income never looks riskier
    "income_per_person": -1,
}
