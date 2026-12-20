import pandas as pd


class DiabetesDataset:

    FEATURES = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    def __init__(self, filepath):
        self.filepath = filepath
        self.features = self.FEATURES

    def load(self):
        df = pd.read_csv(self.filepath)

        X = df[self.features]
        y = df["Outcome"]

        return X, y
