# Diabetes Classification with Scikit-learn, Git and DVC

Binary classification of `diabetes` on a synthetic dataset (5,000 rows, 15 features; 3,230 diabetic, 1,770 non-diabetic).

## Workflow

`raw CSV -> stratified split -> Min-Max scaling -> SMOTE (train only) -> 3 models -> evaluation`

| Path | Contents |
|---|---|
| `src/` | preprocessing, training, evaluation and ablation scripts |
| `notebooks/results.ipynb` | results and confusion matrices |
| `data/` | raw, split, scaled and SMOTE versions (DVC) |
| `models/` | three models and the fitted scaler (DVC) |
| `reports/` | comparison tables and metrics |
| `dvc.yaml`, `dvc.lock` | pipeline definition and file hashes |

## Run

```bash
pip install -r requirements.txt
dvc pull      # needs access to a configured DVC remote
dvc repro     # or rebuild everything from the raw data
```

Without a remote, a fresh clone lacks the raw CSV: copy it to `data/raw/`, then run `dvc repro`.

## Preprocessing

1. **Split:** 80/20, stratified on `diabetes`, seed 42 (4,000 train, 1,000 test).
2. **Scaling:** `MinMaxScaler` fitted on training data only, then applied to both sets, so no test information leaks into training. Test values can fall slightly outside [0, 1].
3. **SMOTE:** applied to the scaled training set only. Classes go from 2,584 diabetic / 1,416 non-diabetic to 2,584 / 2,584.

The test set keeps its original rows, labels and class ratio. SMOTE interpolates, so synthetic rows can have fractional values in binary columns such as `sex` or `smoker`. `SMOTENC` would avoid this.

## Results (test set)

Positive class: diabetic.

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| logistic_regression | 0.9600 | 0.9856 | 0.9520 |
| random_forest | 1.0000 | 1.0000 | 1.0000 |
| svm_rbf | 0.9580 | 0.9809 | 0.9536 |

Random Forest is best on all three metrics. These results are on synthetic data.

## Important limitation

In all 5,000 rows, `diabetes = (fasting_glucose >= 126) OR (hba1c >= 6.5)`. A tree-based model can learn this exactly, so the perfect score reflects how the data was generated, not clinical predictive ability. See `src/ablation.py` for the experiment excluding those two columns.

## DVC note

The raw dataset and generated outputs are DVC-tracked. This GitHub upload contains the DVC metadata and project source; DVC cache/data/model binaries are not included in this Git commit. A configured DVC remote is required for `dvc pull`, or provide `data/raw/synthetic_diabetes.csv` and run `dvc repro`.


---

# Assignment 2 — Serve the model with FastAPI

A REST API for the Assignment 1 Random Forest model is included in this repository.

- API source and schemas: `fastapi_app/`
- Model loader: `fastapi_app/model_loader.py`
- Model rebuild helper: `train_model.py`
- Endpoint tests: `tests/test_api.py`
- Curl test script: `curl_examples.sh`
- Full API setup, endpoint descriptions and curl examples: [README_FASTAPI.md](README_FASTAPI.md)

## Start the API

```bash
pip install -r requirements-api.txt
dvc pull
python train_model.py
uvicorn fastapi_app.main:app --reload
```

The model and scaler binary artifacts are not committed in this source-code upload. The DVC remote must be configured and accessible to retrieve the Assignment 1 data/scaler; otherwise place the Assignment 1 SMOTE training CSV at `data/smote/train.csv` and the scaler at `models/scaler.joblib`, then run `python train_model.py`. The API returns HTTP 503 until both model artifacts are available.

Run curl checks in another terminal using `bash curl_examples.sh`. Capture the actual terminal responses as submission evidence; no successful live curl run is claimed by this repository documentation.
