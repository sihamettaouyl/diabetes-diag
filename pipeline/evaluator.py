from utils.metrics import calculate_metrics


class Evaluator:

    def evaluate(self, model, X_test, y_test):
        probabilities = model.predict_proba(X_test)
        predictions = (probabilities >= 0.5).astype(int)

        metrics = calculate_metrics(y_test, predictions)

        for name, value in metrics.items():
            print(f"{name}: {value:.3f}")

        return metrics
