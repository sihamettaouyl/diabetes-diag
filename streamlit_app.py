
from pathlib import Path

import joblib
import streamlit as st

from app.interface_clinique import ClinicalPredictor


# --------------------------------------------------
# 1. Configuration de l'interface
# --------------------------------------------------

st.set_page_config(
    page_title="DiabetesDiag",
    page_icon="🩺",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "diabetes_model.pkl"


# --------------------------------------------------
# 2. Charger le modèle entraîné
# --------------------------------------------------

@st.cache_resource
def load_predictor():
    model = joblib.load(MODEL_PATH)
    return ClinicalPredictor(model)


st.title("🩺 DiabetesDiag")
st.subheader("Prédiction du diabète")

st.write(
    "Renseignez les caractéristiques ci-dessous pour "
    "obtenir une prédiction du modèle."
)

st.info(
    "Projet pédagogique : cette prédiction ne constitue "
    "pas un diagnostic médical."
)


# --------------------------------------------------
# 3. Vérifier que le modèle existe
# --------------------------------------------------

if not MODEL_PATH.exists():
    st.error(
        "Modèle introuvable. Exécutez d'abord "
        "'python main.py' dans le terminal."
    )
    st.stop()

try:
    predictor = load_predictor()
except Exception as error:
    st.error(f"Impossible de charger le modèle : {error}")
    st.stop()


# --------------------------------------------------
# 4. Formulaire de saisie du patient
# --------------------------------------------------

with st.form("patient_form"):

    st.markdown("### Informations du patient")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Nombre de grossesses",
            min_value=0,
            max_value=20,
            value=1,
            step=1
        )

        glucose = st.number_input(
            "Glucose",
            min_value=0.0,
            max_value=400.0,
            value=120.0,
            help="Valeur mesurée dans les unités du dataset."
        )

        blood_pressure = st.number_input(
            "Pression artérielle",
            min_value=0.0,
            max_value=250.0,
            value=70.0
        )

        skin_thickness = st.number_input(
            "Épaisseur cutanée",
            min_value=0.0,
            max_value=100.0,
            value=20.0
        )

    with col2:
        insulin = st.number_input(
            "Insuline",
            min_value=0.0,
            max_value=1000.0,
            value=80.0
        )

        bmi = st.number_input(
            "IMC (BMI)",
            min_value=0.0,
            max_value=100.0,
            value=28.0
        )

        pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5
        )

        age = st.number_input(
            "Âge",
            min_value=1,
            max_value=120,
            value=30,
            step=1
        )

    submitted = st.form_submit_button(
        "Analyser les données",
        use_container_width=True
    )


# --------------------------------------------------
# 5. Effectuer la prédiction
# --------------------------------------------------

if submitted:

    patient_data = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree,
        "Age": age
    }

    try:
        result = predictor.diagnose(patient_data)

        st.markdown("---")
        st.subheader("Résultat de la prédiction")

        if result == "Diabétique":
            st.warning(
                "Le modèle classe cet exemple dans la "
                "catégorie diabétique."
            )
        else:
            st.success(
                "Le modèle classe cet exemple dans la "
                "catégorie non diabétique."
            )

        st.caption(
            "Résultat généré par un modèle pédagogique. "
            "Il ne confirme ni n'exclut une maladie."
        )

    except Exception as error:
        st.error(f"Erreur pendant la prédiction : {error}")
