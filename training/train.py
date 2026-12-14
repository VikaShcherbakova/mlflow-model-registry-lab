import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Подключение к MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
)

mlflow.set_experiment("Titanic Survival")

MODEL_NAME = "titanic-survival"

# Выбор модели
parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=["logistic", "random_forest"],
    default="logistic"
)

args = parser.parse_args()

# Загрузка датасета
data_path = (
    Path(__file__).resolve().parent
    / "data"
    / "titanic_train.csv"
)

data = pd.read_csv(data_path)

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]

X = data[features].copy()
y = data["Survived"]

# Разделение данных
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Предобработка данных
preprocessor = ColumnTransformer([
    (
        "age",
        SimpleImputer(strategy="median"),
        ["Age"]
    ),
    (
        "sex",
        OneHotEncoder(handle_unknown="ignore"),
        ["Sex"]
    ),
    (
        "numeric",
        "passthrough",
        ["Pclass", "SibSp", "Parch", "Fare"]
    )
])

# Выбор алгоритма
if args.model == "logistic":
    model_name = "LogisticRegression"

    params = {
        "max_iter": 2000,
        "random_state": 42
    }

    classifier = LogisticRegression(**params)

else:
    model_name = "RandomForestClassifier"

    params = {
        "n_estimators": 100,
        "max_depth": 5,
        "random_state": 42
    }

    classifier = RandomForestClassifier(**params)

# Объединение предобработки и модели
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

# Запуск обучения и логирование
with mlflow.start_run(run_name=model_name):

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    mlflow.log_params({
        "model_type": model_name,
        "test_size": 0.2,
        "imputer_strategy": "median",
        **params
    })

    mlflow.log_metrics(metrics)

    # Сигнатура модели
    signature = infer_signature(
        X_train,
        model.predict(X_train)
    )

    # Сохранение и регистрация модели
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name=MODEL_NAME,
        signature=signature,
        input_example=X_train.head(3)
    )

    print("\nModel:", model_name)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nModel successfully registered!")