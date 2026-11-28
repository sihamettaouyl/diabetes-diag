from sklearn.pipeline import Pipeline

from core.model import BaseModel
from core.optimizer import Optimizer
from utils.preprocessing import create_preprocessor


class DiabetesLogisticRegression(BaseModel):

    def __init__(self, features):
        super().__init__(features)

        self.pipeline = Pipeline([
            ("preprocessing", create_preprocessor()),
            ("classifier", Optimizer.create_logistic_regression())
        ])

    def train(self, X, y):
        self.pipeline.fit(X, y)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]
