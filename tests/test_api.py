from fastapi.testclient import TestClient
from fastapi_app.main import app

client = TestClient(app)

def test_root():
    r = client.get("/")
    assert r.status_code == 200 and "Welcome" in r.json()["message"]

def test_health():
    r = client.get("/health")
    assert r.status_code in (200, 503)
    assert "status" in r.json()

def test_model_info():
    assert client.get("/model").status_code in (200, 503)

def test_invalid_value():
    data = {"age":35,"sex":0,"bmi":-2,"systolic_bp":120,"diastolic_bp":80,
    "fasting_glucose":110,"hba1c":5.5,"fasting_insulin":10,"total_cholesterol":180,
    "hdl":50,"ldl":100,"triglycerides":130,"smoker":0,"physically_active":1,
    "family_history_diabetes":0}
    assert client.post("/predict", json=data).status_code == 422

def test_missing_field():
    assert client.post("/predict", json={"age":35}).status_code == 422
