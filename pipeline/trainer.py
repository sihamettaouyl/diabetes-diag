import os
import joblib
from sklearn.model_selection import train_test_split

from core.dataset import DiabetesDataset
from core.logistic_regression import DiabetesLogisticRegression


class Trainer:

    def __init__(self, data_path):
        self.data_path = data_path

    def run(self):
        dataset = DiabetesDataset(self.data_path)
        X, y = dataset.load()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        model = DiabetesLogisticRegression(
            features=dataset.features
        )

        model.train(X_train, y_train)

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/diabetes_model.pkl")

        print("Modèle entraîné et sauvegardé.")

        return model, X_test, y_test
