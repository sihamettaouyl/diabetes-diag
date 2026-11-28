class ClinicalPredictor:

    def __init__(self, trained_model):
        self.model = trained_model
        self.features = trained_model.features

    def diagnose(self, patient_data):
        for feature in self.features:
            if feature not in patient_data:
                raise ValueError(
                    f"Caractéristique manquante : {feature}"
                )

        X = [[patient_data[f] for f in self.features]]

        probability = self.model.predict_proba(X)[0]

        if probability >= 0.99:
            return "Diabétique"
        else:
            return "Non diabétique"
