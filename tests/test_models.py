import numpy as np
import pytest

from core.dataset import DiabetesDataset
from core.logistic_regression import DiabetesLogisticRegression
from core.model import BaseModel
from core.neural_network import DiabetesNeuralNetwork
from core.svm import DiabetesSVM


@pytest.fixture(scope="module")
def xy(data_path):
    ds = DiabetesDataset(data_path)
    X, y = ds.load()
    return ds.features, X, y


def test_base_model_is_abstract():
    with pytest.raises(TypeError):
        BaseModel(["a"])


@pytest.mark.parametrize(
    "model_class", [DiabetesLogisticRegression, DiabetesNeuralNetwork, DiabetesSVM]
)
def test_models_train_and_predict_probabilities(model_class, xy):
    features, X, y = xy
    model = model_class(features)
    model.train(X, y)
    proba = model.predict_proba(X)
    assert isinstance(model, BaseModel)
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))
