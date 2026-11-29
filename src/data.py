"""Load, clean and split the Give Me Some Credit data."""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, FEATURES, LATE_FEATURES, RENAME, SEED, TARGET, UTILIZATION_CAP


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download cs-training.csv from the Give Me Some Credit "
            "competition on Kaggle and put it in the data/ folder."
        )
    return pd.read_csv(path, index_col=0).rename(columns=RENAME)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned frame plus a report of what was changed and how many rows it hit."""
    report = {"rows_raw": len(df), "default_rate_raw": float(df[TARGET].mean())}

    # 1. Impossible ages
    bad_age = df["age"] < 18
    # 2. 96 and 98 in the late payment columns are survey style codes, not counts
    coded_late = (df[LATE_FEATURES] >= 90).any(axis=1)
    report["dropped_age_under_18"] = int(bad_age.sum())
    report["dropped_coded_late_counts"] = int((coded_late & ~bad_age).sum())
    df = df[~bad_age & ~coded_late].copy()

    # 3. debt_ratio is monthly debt / monthly income. Where income is missing
    #    (or zero) the column holds the raw monthly debt amount instead, so the
    #    same column means two different things. Rebuild one consistent column,
    #    monthly_debt, and let the pipeline derive the ratio again.
    income = df["monthly_income"]
    no_income = income.isna()
    report["missing_income"] = int(no_income.sum())
    report["missing_income_share_whole_number_debt_ratio"] = float(
        (df.loc[no_income, "debt_ratio"] % 1 == 0).mean()
    )
    df["monthly_debt"] = df["debt_ratio"] * income.fillna(1).clip(lower=1)
    df = df.drop(columns="debt_ratio")

    # 4. Utilization far above 1 is a data error
    report["utilization_capped"] = int((df["revolving_utilization"] > UTILIZATION_CAP).sum())
    df["revolving_utilization"] = df["revolving_utilization"].clip(upper=UTILIZATION_CAP)

    report["missing_dependents"] = int(df["dependents"].isna().sum())
    report["rows_clean"] = len(df)
    report["default_rate_clean"] = float(df[TARGET].mean())
    return df[[TARGET, *FEATURES]], report


def split(df: pd.DataFrame):
    """70 / 15 / 15 train, validation and test split, stratified on the target."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df[TARGET], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest[TARGET], random_state=SEED)
    return train, val, test


def fill_missing(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    """Fill missing income and dependents with medians taken from the training split only."""
    df = df.fillna(medians)
    df["dependents"] = df["dependents"].astype(int)
    return df


def prepare(path=DATA_PATH):
    """Everything train.py and recourse.py need: filled splits, the medians used and the cleaning report."""
    df, report = clean(load_raw(path))
    train, val, test = split(df)
    medians = {
        "monthly_income": float(train["monthly_income"].median()),
        "dependents": float(train["dependents"].median()),
    }
    train, val, test = (fill_missing(part, medians) for part in (train, val, test))
    return train, val, test, medians, report
