"""Evaluate every model on the held-out test set."""
import json
from pathlib import Path
import joblib
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

p = yaml.safe_load(open("params.yaml"))
test = pd.read_csv("data/scaled/test.csv")
X, y = test.drop(columns=p["target"]), test[p["target"]]
rows, metrics = [], {}
for name in ["logistic_regression", "random_forest", "svm_rbf"]:
    pred = joblib.load(f"models/{name}.joblib").predict(X)
    m = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred), "recall": recall_score(y, pred)}
    metrics[name] = {k: round(float(v), 4) for k, v in m.items()}
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    rows.append({"model": name, **metrics[name], "TN": tn, "FP": fp, "FN": fn, "TP": tp})
Path("reports").mkdir(exist_ok=True)
table = pd.DataFrame(rows)
table.to_csv("reports/comparison.csv", index=False)
json.dump(metrics, open("reports/metrics.json", "w"), indent=2)
print(table.to_string(index=False))
