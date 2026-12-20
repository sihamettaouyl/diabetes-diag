import importlib

import pytest
from fastapi.testclient import TestClient

from core.dataset import DiabetesDataset
from core.logistic_regression import DiabetesLogisticRegression
from pipeline.trainer import Trainer


@pytest.fixture
def client(data_path, tmp_path, monkeypatch):
    # app.app charge ./models/diabetes_model.pkl à l'import : on l'entraîne d'abord.
    monkeypatch.chdir(tmp_path)
    Trainer(data_path, DiabetesLogisticRegression(DiabetesDataset.FEATURES)).run()
    import app.app as api
    importlib.reload(api)
    return TestClient(api.app)


def test_diagnose_returns_a_result(client, patient):
    response = client.post("/diagnose", json=patient)
    assert response.status_code == 200
    assert response.json()["result"] in {"Diabétique", "Non diabétique"}


def test_invalid_payload_is_rejected(client):
    response = client.post("/diagnose", json={"Glucose": "abc"})
    assert response.status_code == 422
