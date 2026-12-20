from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Interface Stratégie : contrat commun à tous les modèles."""

    def __init__(self, features):
        self.features = features

    @abstractmethod
    def train(self, X, y):
        pass

    @abstractmethod
    def predict_proba(self, X):
        pass
