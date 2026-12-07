import pandas as pd
import joblib
import json

from prefect import task, flow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import *
from sklearn.base import clone

@task
def load_data():
    return pd.read_csv("set2_employee_attrition.csv")

@task
def preprocess(df):
    df = df.dropna().drop_duplicates()
    X = df.drop("attrition", axis=1)
    y = df["attrition"].map({"yes":1, "no":0})

    return train_test_split(
        X, y, test_size=0.2,
        random_state=42, stratify=y
    )

@task
def train(X_train, y_train):
    num = X_train.select_dtypes(include="number").columns
    cat = X_train.select_dtypes(exclude="number").columns

    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)
    ])

    models = {
        "LR": LogisticRegression(
            max_iter=1000, class_weight="balanced"),
        "RF": RandomForestClassifier(
            random_state=42, class_weight="balanced")
    }

    trained = {}

    for name, model in models.items():
        pipe = Pipeline([
            ("pre", clone(pre)),
            ("model", model)
        ])
        pipe.fit(X_train, y_train)
        trained[name] = pipe

    return trained

@task
def evaluate(models, X_test, y_test):
    best_f1 = -1

    for name, model in models.items():
        pred = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0)
        }

        print(name, metrics)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = model
            best_name = name
            best_metrics = metrics

    joblib.dump(best_model, "best_model.pkl")

    with open("metrics.json", "w") as f:
        json.dump(best_metrics, f)

    print("Best Model:", best_name)
    return best_metrics

@flow
def attrition_pipeline():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess(df)
    models = train(X_train, y_train)
    return evaluate(models, X_test, y_test)

if __name__ == "__main__":
    attrition_pipeline()
