import joblib
import numpy as np
import pytest

from core.dataset import DiabetesDataset
from core.model import BaseModel
from core.model_registry import MODELS, create_model
from pipeline.trainer import Trainer


class ConstantModel(BaseModel):
    """Stratégie inconnue du projet : Trainer doit l'accepter telle quelle."""

    def train(self, X, y):
        self.trained_rows = len(X)

    def predict_proba(self, X):
        return np.full(len(X), 0.5)


@pytest.mark.parametrize("name", MODELS)
def test_trainer_works_with_every_strategy(name, data_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = create_model(name, DiabetesDataset.FEATURES)
    Trainer(data_path, model).run()
    saved = joblib.load("models/diabetes_model.pkl")
    assert type(saved) is MODELS[name]


def test_trainer_accepts_a_new_strategy_without_change(data_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    strategy = ConstantModel(DiabetesDataset.FEATURES)
    model, X_test, _ = Trainer(data_path, strategy).run()
    assert model is strategy
    assert model.trained_rows > len(X_test)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Modèle inconnu"):
        create_model("inconnu", DiabetesDataset.FEATURES)
