import numpy as np
import pytest

from app.interface_clinique import ClinicalPredictor


class FakeModel:
    """Faux modèle : le prédicteur marche avec tout objet ayant predict_proba()."""

    features = ["Glucose", "Age"]

    def __init__(self, proba):
        self.proba = proba

    def predict_proba(self, X):
        return np.array([self.proba])


def test_diagnose_diabetic_above_threshold():
    predictor = ClinicalPredictor(FakeModel(0.8))
    assert predictor.diagnose({"Glucose": 180, "Age": 50}) == "Diabétique"


def test_diagnose_healthy_below_threshold():
    predictor = ClinicalPredictor(FakeModel(0.2))
    assert predictor.diagnose({"Glucose": 90, "Age": 25}) == "Non diabétique"


def test_threshold_is_inclusive():
    predictor = ClinicalPredictor(FakeModel(0.5))
    assert predictor.diagnose({"Glucose": 120, "Age": 40}) == "Diabétique"


def test_missing_feature_raises():
    predictor = ClinicalPredictor(FakeModel(0.9))
    with pytest.raises(ValueError, match="Age"):
        predictor.diagnose({"Glucose": 120})
