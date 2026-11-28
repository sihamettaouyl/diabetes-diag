import pytest

from utils.metrics import calculate_metrics


def test_perfect_prediction():
    m = calculate_metrics([0, 1, 1, 0], [0, 1, 1, 0])
    assert all(v == pytest.approx(1.0) for v in m.values())


def test_known_values():
    # TP=1, FP=1, FN=1, TN=1
    m = calculate_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1_score"] == pytest.approx(0.5)


def test_no_positive_prediction_does_not_crash():
    m = calculate_metrics([1, 0], [0, 0])
    assert m["precision"] == 0.0
