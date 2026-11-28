import os

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "patient_data.csv")

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]


@pytest.fixture(scope="session")
def data_path():
    return DATA_PATH


@pytest.fixture(scope="session")
def dataframe(data_path):
    return pd.read_csv(data_path)


@pytest.fixture
def patient():
    return {
        "Pregnancies": 2, "Glucose": 150, "BloodPressure": 75,
        "SkinThickness": 30, "Insulin": 120, "BMI": 33.0,
        "DiabetesPedigreeFunction": 0.6, "Age": 45,
    }
