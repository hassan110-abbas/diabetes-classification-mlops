# Diabetes Prediction REST API — FastAPI Assignment

This assignment serves the best-performing Assignment 1 classifier through a REST API.

## Selected model and preprocessing

Assignment 1 selected the Random Forest classifier (reported test accuracy: 1.0000). Inference applies the saved MinMaxScaler fitted on the training data, then calls the saved RandomForestClassifier. The API loads models/random_forest.joblib and models/scaler.joblib.

**Important artifact setup:** binary model artifacts are not committed in this source-only submission. The API reports HTTP 503 until the Assignment 1 artifacts are present. Run dvc pull if your DVC remote is configured, then run python train_model.py. Alternatively copy data/smote/train.csv and models/scaler.joblib from Assignment 1 to the matching paths and run python train_model.py. This generates models/random_forest.joblib from the Assignment 1 SMOTE training set.

## Directory structure

- fastapi_app/main.py — FastAPI application and routes
- fastapi_app/schemas.py — Pydantic request and response models
- fastapi_app/model_loader.py — loads trained model and scaler
- train_model.py — recreates selected Assignment 1 model from DVC output
- tests/test_api.py — endpoint and validation tests
- curl_examples.sh — curl test commands
- requirements-api.txt — API dependencies

## Installation

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-api.txt
dvc pull
python train_model.py
```

Start the API:

```bash
uvicorn fastapi_app.main:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | / | Welcome message |
| GET | /health | API/model readiness |
| GET | /model | Deployed model metadata |
| POST | /predict | Diabetes prediction from 15 patient features |

All 15 fields are required: age, sex, bmi, systolic_bp, diastolic_bp, fasting_glucose, hba1c, fasting_insulin, total_cholesterol, hdl, ldl, triglycerides, smoker, physically_active, family_history_diabetes. Binary variables are encoded as 0/1. Additional fields are rejected.

## Curl examples

Health:

```bash
curl -i http://127.0.0.1:8000/health
```

Model metadata:

```bash
curl -i http://127.0.0.1:8000/model
```

Valid prediction:

```bash
curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"age":57,"sex":1,"bmi":25.6,"systolic_bp":118,"diastolic_bp":87,"fasting_glucose":100,"hba1c":4.7,"fasting_insulin":22.1,"total_cholesterol":160,"hdl":51,"ldl":30,"triglycerides":107,"smoker":0,"physically_active":1,"family_history_diabetes":0}'
```

Invalid value (BMI below permitted range; expected HTTP 422):

```bash
curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"age":57,"sex":1,"bmi":-2,"systolic_bp":118,"diastolic_bp":87,"fasting_glucose":100,"hba1c":4.7,"fasting_insulin":22.1,"total_cholesterol":160,"hdl":51,"ldl":30,"triglycerides":107,"smoker":0,"physically_active":1,"family_history_diabetes":0}'
```

Missing field (family_history_diabetes omitted; expected HTTP 422):

```bash
curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"age":57,"sex":1,"bmi":25.6,"systolic_bp":118,"diastolic_bp":87,"fasting_glucose":100,"hba1c":4.7,"fasting_insulin":22.1,"total_cholesterol":160,"hdl":51,"ldl":30,"triglycerides":107,"smoker":0,"physically_active":1}'
```

Run all commands with bash curl_examples.sh. These are test commands, not claimed execution evidence; capture your terminal output after running them against the started server.

## Automated tests

```bash
pytest -q
```

## Validation and errors

Pydantic enforces required fields, types and numeric bounds; unknown fields are forbidden. Invalid or missing values return HTTP 422 with validation details. Missing model artifacts return HTTP 503 from readiness/model/predict endpoints. Unexpected inference failures return HTTP 500.

## Limitation

The Assignment 1 dataset is synthetic and its diabetes label is directly determined using fasting glucose and HbA1c thresholds. Therefore the perfect Random Forest score is a property of the synthetic label-generation rule, not evidence of clinical diagnostic performance. This API is for coursework demonstration only and must not be used for medical decisions.
