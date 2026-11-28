import joblib

from fastapi import FastAPI
from pydantic import BaseModel

from app.interface_clinique import ClinicalPredictor


app = FastAPI(title="Diabetes Diagnosis API")

model = joblib.load("models/diabetes_model.pkl")
predictor = ClinicalPredictor(model)


class PatientData(BaseModel):
    Pregnancies: int
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int


@app.post("/diagnose")
def diagnose(patient: PatientData):
    patient_data = patient.model_dump()

    result = predictor.diagnose(patient_data)

    return {"result": result}
