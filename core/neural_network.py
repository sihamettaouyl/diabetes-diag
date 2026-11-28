from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier

from core.model import BaseModel
from utils.preprocessing import create_preprocessor


class DiabetesNeuralNetwork(BaseModel):

    def __init__(self, features):
        super().__init__(features)

        self.pipeline = Pipeline([
            ("preprocessing", create_preprocessor()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(32, 16),
                max_iter=500,
                random_state=42
            ))
        ])

    def train(self, X, y):
        self.pipeline.fit(X, y)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]
