from core.logistic_regression import DiabetesLogisticRegression
from core.neural_network import DiabetesNeuralNetwork
from core.svm import DiabetesSVM


# Seul endroit à modifier pour rendre un nouveau modèle disponible.
MODELS = {
    "logistic_regression": DiabetesLogisticRegression,
    "neural_network": DiabetesNeuralNetwork,
    "svm": DiabetesSVM,
}


def create_model(name, features):
    if name not in MODELS:
        raise ValueError(
            f"Modèle inconnu : {name}. "
            f"Modèles disponibles : {', '.join(MODELS)}"
        )

    return MODELS[name](features)
