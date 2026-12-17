"""Train three classifiers on the SMOTE-balanced training set."""
import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

p = yaml.safe_load(open("params.yaml"))
train = pd.read_csv("data/smote/train.csv")
X, y = train.drop(columns=p["target"]), train[p["target"]]
models = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=p["seed"]),
    "random_forest": RandomForestClassifier(n_estimators=200, random_state=p["seed"]),
    "svm_rbf": SVC(kernel="rbf", random_state=p["seed"]),
}
for name, model in models.items():
    model.fit(X, y)
    joblib.dump(model, f"models/{name}.joblib", compress=3)
    print("saved", name)
