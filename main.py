from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator


if __name__ == "__main__":
    trainer = Trainer("data/patient_data.csv")

    model, X_test, y_test = trainer.run()

    evaluator = Evaluator()
    evaluator.evaluate(model, X_test, y_test)
