import os

from core.dataset import DiabetesDataset
from core.logistic_regression import DiabetesLogisticRegression
from pipeline.evaluator import Evaluator
from pipeline.trainer import Trainer


def test_trainer_saves_model_and_returns_test_set(data_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # le modèle est écrit dans ./models/
    strategy = DiabetesLogisticRegression(DiabetesDataset.FEATURES)
    model, X_test, y_test = Trainer(data_path, strategy).run()
    assert os.path.exists(tmp_path / "models" / "diabetes_model.pkl")
    assert len(X_test) == len(y_test) > 0


def test_evaluator_returns_all_metrics(data_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    strategy = DiabetesLogisticRegression(DiabetesDataset.FEATURES)
    model, X_test, y_test = Trainer(data_path, strategy).run()
    metrics = Evaluator().evaluate(model, X_test, y_test)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1_score"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())
