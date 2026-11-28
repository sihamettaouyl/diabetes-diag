from core.dataset import DiabetesDataset
from tests.conftest import FEATURES


def test_load_returns_features_and_target(data_path):
    X, y = DiabetesDataset(data_path).load()
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) > 0


def test_target_is_binary(data_path):
    _, y = DiabetesDataset(data_path).load()
    assert set(y.unique()) <= {0, 1}


def test_csv_has_no_missing_values(dataframe):
    assert not dataframe.isnull().any().any()
