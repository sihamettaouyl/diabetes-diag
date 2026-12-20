from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from core.model import BaseModel
from utils.preprocessing import create_preprocessor


class DiabetesSVM(BaseModel):

    def __init__(self, features):
        super().__init__(features)

        # Un SVM ne fournit pas de probabilités : on calibre ses scores
        # pour respecter le contrat predict_proba() de BaseModel.
        self.pipeline = Pipeline([
            ("preprocessing", create_preprocessor()),
            ("classifier", CalibratedClassifierCV(
                SVC(kernel="rbf", random_state=42),
                ensemble=False
            ))
        ])

    def train(self, X, y):
        self.pipeline.fit(X, y)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]
