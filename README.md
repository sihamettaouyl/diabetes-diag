# 🩺 DiabetesDiag — Application de prédiction du diabète

**Objectifs :**
- Charger et préparer un dataset.
- Entraîner un modèle de classification.
- Évaluer les performances du modèle.
- Sauvegarder le modèle entraîné.
- Proposer une interface graphique pour saisir les données et afficher une prédiction.

> **Avertissement :** ce projet est pédagogique. Les prédictions ne constituent pas un diagnostic médical et ne doivent pas être utilisées pour prendre des décisions de santé.

## 2. Technologies utilisées

- Python 3.10
- Pandas et NumPy
- Scikit-learn
- Joblib
- Streamlit

## 3. Architecture du projet

```text
diabetes_diag/
│
├── data/
│   └── patient_data.csv
│
├── core/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── logistic_regression.py
│   ├── neural_network.py
│   ├── svm.py
│   ├── model_registry.py
│   └── optimizer.py
│
├── pipeline/
│   ├── __init__.py
│   ├── trainer.py
│   └── evaluator.py
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py
│   └── metrics.py
│
├── app/
│   ├── __init__.py
│   ├── interface_clinique.py
│   └── app.py
│
├── models/
│   └── diabetes_model.pkl
│
├── main.py
├── streamlit_app.py
├── requirements.txt
└── README.md
```

Le fichier `models/diabetes_model.pkl` est généré après l'entraînement. Il n'est pas nécessaire de le créer manuellement.

## 4. Rôle des principaux fichiers

| Fichier | Description |
|---|---|
| `core/dataset.py` | Charge le dataset et sépare les caractéristiques de la cible. |
| `core/model.py` | Définit l'interface commune des modèles. |
| `core/logistic_regression.py` | Implémente la régression logistique. |
| `core/neural_network.py` | Propose un modèle neuronal alternatif. |
| `core/svm.py` | Implémente le SVM. |
| `core/model_registry.py` | Associe un nom à chaque modèle disponible. |
| `core/optimizer.py` | Configure le classificateur. |
| `utils/preprocessing.py` | Gère les valeurs manquantes et la normalisation. |
| `utils/metrics.py` | Calcule les métriques de classification. |
| `pipeline/trainer.py` | Entraîne et sauvegarde le modèle. |
| `pipeline/evaluator.py` | Évalue le modèle sur les données de test. |
| `app/interface_clinique.py` | Implémente la classe `ClinicalPredictor`. |
| `streamlit_app.py` | Fournit l'interface graphique. |
| `main.py` | Lance l'entraînement et l'évaluation. |

## 5. Installation

### Prérequis

- Python 3.10 ou version compatible.
- Visual Studio Code (facultatif).
- Un terminal PowerShell ou équivalent.

### Étape 1 — Créer l'environnement virtuel

Depuis le dossier du projet :

```powershell
py -3.10 -m venv .venv
```

### Étape 2 — Activer l'environnement

Sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

### Étape 3 — Installer les dépendances

```powershell
python -m pip install -r requirements.txt
```

## 6. Préparer les données

Placer le fichier `patient_data.csv` dans le dossier `data/`.

Le dataset doit contenir les colonnes suivantes :

```text
Pregnancies
Glucose
BloodPressure
SkinThickness
Insulin
BMI
DiabetesPedigreeFunction
Age
Outcome
```

La colonne `Outcome` représente la cible :
- `0` : classe non diabétique.
- `1` : classe diabétique.

Les exemples fictifs utilisés pendant le développement servent uniquement à vérifier le fonctionnement technique du projet. Ils ne permettent pas d'évaluer la fiabilité médicale du modèle.

## 7. Entraîner et évaluer le modèle

À la racine du projet, exécuter :

```powershell
python main.py
```

Par défaut, le modèle est la régression logistique. Pour en choisir un autre :

```powershell
python main.py --model svm
python main.py --model neural_network
```

Le programme :
1. Charge les données.
2. Sépare les données d'entraînement et de test.
3. Entraîne le modèle.
4. Sauvegarde le modèle dans `models/diabetes_model.pkl`.
5. Affiche les métriques d'évaluation.

Les métriques calculées sont :
- Accuracy
- Precision
- Recall
- F1-score

### Design pattern Stratégie

| Rôle | Élément |
|---|---|
| Stratégie (interface) | `BaseModel` |
| Stratégies concrètes | `DiabetesLogisticRegression`, `DiabetesNeuralNetwork`, `DiabetesSVM` |
| Contexte | `Trainer` |
| Client | `main.py` |

`Trainer` reçoit le modèle dans son constructeur et n'utilise que l'interface `BaseModel`.
Pour ajouter un modèle : créer une classe qui hérite de `BaseModel`, puis l'ajouter au
dictionnaire `MODELS` de `core/model_registry.py`. Le pipeline ne change pas.

## 8. Lancer l'interface graphique

Après avoir entraîné le modèle, exécuter :

```powershell
python -m streamlit run streamlit_app.py
```

L'interface s'ouvre normalement dans le navigateur à l'adresse :

http://localhost:8501

L'utilisateur peut renseigner les huit caractéristiques et cliquer sur **Analyser les données** pour afficher la prédiction.

Aucune API FastAPI ni aucun serveur Uvicorn ne sont nécessaires pour cette interface.

## 9. Principe de la classe ClinicalPredictor

La classe `ClinicalPredictor` reçoit un modèle déjà entraîné et expose une méthode :

```python
diagnose(patient_data)
```

Elle récupère la probabilité estimée de la classe diabétique et applique le seuil suivant :

- Probabilité supérieure ou égale à `0.5` : `Diabétique`.
- Probabilité inférieure à `0.5` : `Non diabétique`.

Le seuil de 0,5 est une règle de classification pédagogique, pas un seuil médical validé.






## CI/CD (GitHub Actions)

Le workflow `.github/workflows/ci.yml` s'exécute automatiquement à chaque `push` :

| Stage | Rôle | Outil |
|-------|------|-------|
| `lint` | Qualité du code | flake8 |
| `test` | Tests unitaires + API (échec = pipeline rouge) | pytest |
| `build` | Entraîne le modèle, construit l'image Docker | python, docker |
| `deploy` | Publie l'image sur ghcr.io (branche `main` uniquement) | docker |

Lancer la même chose en local :

```bash
pip install -r requirements-dev.txt
flake8 .
pytest --cov=.
```
