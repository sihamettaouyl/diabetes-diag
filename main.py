import argparse

from core.dataset import DiabetesDataset
from core.model_registry import MODELS, create_model
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default="logistic_regression",
        help="Modèle à entraîner"
    )
    args = parser.parse_args()

    # Le client choisit la stratégie et la transmet au contexte (Trainer).
    model = create_model(args.model, DiabetesDataset.FEATURES)
    trainer = Trainer("data/patient_data.csv", model)

    model, X_test, y_test = trainer.run()

    evaluator = Evaluator()
    evaluator.evaluate(model, X_test, y_test)
