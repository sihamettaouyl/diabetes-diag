import os
import joblib
from sklearn.model_selection import train_test_split

from core.dataset import DiabetesDataset


class Trainer:
    """Contexte : entraîne la stratégie reçue, sans savoir laquelle."""

    def __init__(self, data_path, model):
        self.data_path = data_path
        self.model = model

    def run(self):
        dataset = DiabetesDataset(self.data_path)
        X, y = dataset.load()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        self.model.train(X_train, y_train)

        os.makedirs("models", exist_ok=True)
        joblib.dump(self.model, "models/diabetes_model.pkl")

        print("Modèle entraîné et sauvegardé.")

        return self.model, X_test, y_test
