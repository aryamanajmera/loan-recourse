import numpy as np
import pytest

from src.train import evaluate, pick_threshold


def test_evaluate_counts_precision_and_recall_at_the_cutoff():
    y = np.array([1, 1, 0, 0, 0])
    risk = np.array([0.9, 0.4, 0.6, 0.2, 0.1])
    result = evaluate(y, risk, 0.5)        # rejects the first and third applicant
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["approval_rate"] == pytest.approx(0.6)


def test_pick_threshold_finds_the_cutoff_that_separates_the_classes():
    y = np.array([0, 0, 0, 1, 1])
    risk = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    cutoff = pick_threshold(y, risk)
    assert 0.3 < cutoff <= 0.7
