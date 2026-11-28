import numpy as np
import pandas as pd

from utils.preprocessing import create_preprocessor


def test_scaler_centers_data():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    out = create_preprocessor().fit_transform(X)
    assert np.allclose(out.mean(axis=0), 0)


def test_missing_values_are_imputed():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, np.nan]})
    out = create_preprocessor().fit_transform(X)
    assert not np.isnan(out).any()
