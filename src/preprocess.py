"""Stratified split -> Min-Max scaling (fit on train) -> SMOTE (train only)."""
from pathlib import Path
import joblib
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

p = yaml.safe_load(open("params.yaml"))
target, seed = p["target"], p["seed"]
df = pd.read_csv("data/raw/synthetic_diabetes.csv")
X, y = df.drop(columns=target), df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=p["test_size"], stratify=y, random_state=seed)

def save(features, labels, folder, name):
    Path(folder).mkdir(parents=True, exist_ok=True)
    features.assign(**{target: labels}).to_csv(f"{folder}/{name}.csv", index=False)

save(X_train, y_train, "data/split", "train")
save(X_test, y_test, "data/split", "test")
scaler = MinMaxScaler().fit(X_train)
train_s = pd.DataFrame(scaler.transform(X_train), columns=X.columns, index=X_train.index)
test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
save(train_s, y_train, "data/scaled", "train")
save(test_s, y_test, "data/scaled", "test")
X_res, y_res = SMOTE(random_state=seed).fit_resample(train_s, y_train)
save(X_res, y_res, "data/smote", "train")
Path("models").mkdir(exist_ok=True)
joblib.dump(scaler, "models/scaler.joblib")
print("train before SMOTE:", y_train.value_counts().to_dict())
print("train after SMOTE: ", y_res.value_counts().to_dict())
print("test:              ", y_test.value_counts().to_dict())
