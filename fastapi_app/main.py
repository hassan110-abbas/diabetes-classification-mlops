from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from .schemas import PatientInput, PredictionResponse
from .model_loader import load_artifacts, MODEL_NAME

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model, app.state.scaler = load_artifacts()
        app.state.model_error = None
    except Exception as exc:
        app.state.model = app.state.scaler = None
        app.state.model_error = str(exc)
    yield

app = FastAPI(title="Diabetes Prediction API", version="1.0.0", lifespan=lifespan)

@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={
        "detail": exc.errors(),
        "message": "Invalid request: check required fields, types and allowed ranges."
    })

@app.get("/")
def root():
    return {"message": "Welcome to the Diabetes Prediction API", "docs": "/docs"}

@app.get("/health")
def health():
    ready = app.state.model is not None
    return JSONResponse(status_code=200 if ready else 503, content={
        "status": "ok" if ready else "model_not_loaded", "model_loaded": ready
    })

@app.get("/model")
def model_info():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail=app.state.model_error)
    return {
        "model_name": MODEL_NAME,
        "algorithm": "RandomForestClassifier",
        "selected_from": "Assignment 1; test accuracy 1.0000",
        "preprocessing": "MinMaxScaler fitted on training data",
        "input_features": list(app.state.scaler.feature_names_in_),
        "positive_class": "diabetes (1)"
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientInput):
    if app.state.model is None or app.state.scaler is None:
        raise HTTPException(status_code=503, detail="Model artifacts unavailable. Run python train_model.py.")
    try:
        row = pd.DataFrame([patient.model_dump()])
        row = row[list(app.state.scaler.feature_names_in_)]
        pred = int(app.state.model.predict(app.state.scaler.transform(row))[0])
        return PredictionResponse(
            model_name=MODEL_NAME, prediction=pred,
            prediction_label="Diabetic" if pred == 1 else "Non-diabetic"
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}")
