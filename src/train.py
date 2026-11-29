"""Train the three models, pick an approval threshold for each and compare them.

Run from the project root:  python -m src.train
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from .config import ACTIONABLE, FEATURES, MODEL_NAMES, MODELS_DIR, MONOTONE_RULES, REPORTS_DIR, SEED, TARGET
from .data import prepare
from .features import add_features


XGBOOST_SETTINGS = dict(
    n_estimators=300, learning_rate=0.05, max_depth=4,
    subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=4,
)


def build_models() -> dict:
    """Each model is a pipeline that takes the ten raw features as input."""
    def features():
        return ("features", FunctionTransformer(add_features))

    return {
        "logistic_regression": Pipeline([
            features(),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "gradient_boosting": Pipeline([
            features(),
            ("model", XGBClassifier(**XGBOOST_SETTINGS)),
        ]),
        "neural_network": Pipeline([
            features(),
            ("scale", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(32, 16), early_stopping=True, max_iter=200, random_state=SEED,
            )),
        ]),
        # Same XGBoost settings, plus the rules in config.MONOTONE_RULES
        "gradient_boosting_monotone": Pipeline([
            features(),
            ("model", XGBClassifier(**XGBOOST_SETTINGS, monotone_constraints=MONOTONE_RULES)),
        ]),
    }


def pick_threshold(y_true, p_default) -> float:
    """Reject when P(default) >= threshold. Pick the threshold with the best F1 on validation data."""
    precision, recall, thresholds = precision_recall_curve(y_true, p_default)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, p_default, threshold) -> dict:
    rejected = p_default >= threshold
    tp = int((rejected & (y_true == 1)).sum())
    precision = tp / max(int(rejected.sum()), 1)
    recall = tp / max(int((y_true == 1).sum()), 1)
    return {
        "roc_auc": float(roc_auc_score(y_true, p_default)),
        "pr_auc": float(average_precision_score(y_true, p_default)),
        "brier": float(brier_score_loss(y_true, p_default)),
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "approval_rate": float(1 - rejected.mean()),
    }


def plot_curves(y_true, predictions: dict, path):
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        precision, recall, _ = precision_recall_curve(y_true, p)
        ax_roc.plot(fpr, tpr, label=f"{MODEL_NAMES[name]} ({roc_auc_score(y_true, p):.3f})")
        ax_pr.plot(recall, precision, label=f"{MODEL_NAMES[name]} ({average_precision_score(y_true, p):.3f})")
    ax_roc.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (AUC)")
    ax_pr.axhline(y_true.mean(), color="grey", linestyle="--", linewidth=1)
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision recall curve (average precision)")
    for ax in (ax_roc, ax_pr):
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)

    train, val, test, medians, cleaning = prepare()
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,}  "
          f"default rate {train[TARGET].mean():.3%}")

    metrics, thresholds, test_predictions = {}, {}, {}
    for name, model in build_models().items():
        model.fit(train[FEATURES], train[TARGET])
        thresholds[name] = pick_threshold(val[TARGET], model.predict_proba(val[FEATURES])[:, 1])
        test_predictions[name] = model.predict_proba(test[FEATURES])[:, 1]
        metrics[name] = evaluate(test[TARGET].to_numpy(), test_predictions[name], thresholds[name])
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        print(f"{name:20s} AUC {metrics[name]['roc_auc']:.4f}  PR AUC {metrics[name]['pr_auc']:.4f}")

    # Everything the recourse step and the app need besides the models themselves.
    # Only summary statistics go in here, never rows of the Kaggle data.
    spread = (train[FEATURES] - train[FEATURES].median()).abs().median()  # median absolute deviation
    spread = spread.where(spread > 0, train[FEATURES].std())
    meta = {
        "features": FEATURES,
        "thresholds": thresholds,
        "medians": medians,
        "mad": {f: float(spread[f]) for f in ACTIONABLE},
        "feature_min": {f: float(train[f].min()) for f in FEATURES},
        "feature_max": {f: float(train[f].max()) for f in FEATURES},
        "cleaning": cleaning,
    }
    (MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    table = pd.DataFrame(metrics).T.rename(index=MODEL_NAMES)
    table = table[["roc_auc", "pr_auc", "brier", "threshold", "precision", "recall", "f1", "approval_rate"]]
    (REPORTS_DIR / "model_comparison.md").write_text(table.round(4).to_markdown() + "\n")
    plot_curves(test[TARGET].to_numpy(), test_predictions, REPORTS_DIR / "figures" / "roc_pr_curves.png")
    print("\n" + table.round(4).to_string())


if __name__ == "__main__":
    main()
