"""Supplementary: repeat the experiment without the two label-defining columns."""
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.svm import SVC

p = yaml.safe_load(open("params.yaml"))
target, seed = p["target"], p["seed"]
drop = [target, "fasting_glucose", "hba1c"]
train = pd.read_csv("data/scaled/train.csv")
test = pd.read_csv("data/scaled/test.csv")
X, y = SMOTE(random_state=seed).fit_resample(train.drop(columns=drop), train[target])
X_test, y_test = test.drop(columns=drop), test[target]
models = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=seed),
    "svm_rbf": SVC(kernel="rbf", random_state=seed),
}
rows = []
for name, model in models.items():
    pred = model.fit(X, y).predict(X_test)
    rows.append({"model": name, "accuracy": round(accuracy_score(y_test, pred), 4), "precision": round(precision_score(y_test, pred), 4), "recall": round(recall_score(y_test, pred), 4)})
table = pd.DataFrame(rows)
table.to_csv("reports/ablation.csv", index=False)
print(table.to_string(index=False))
