import os
from typing import Literal, Optional

import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field
from mlflow import MlflowClient


MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

MODEL_NAME = "titanic-survival"
MODEL_ALIAS = "champion"

client = MlflowClient()

version = client.get_model_version_by_alias(
    MODEL_NAME,
    MODEL_ALIAS
).version

model = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
)

MODEL_VERSION = f"v{version}"

print(f"Loaded model: {MODEL_NAME}, version: {version}")


app = FastAPI(
    title="Titanic Inference API",
    version="4.0"
)


class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: Literal["male", "female"]
    Age: Optional[float] = Field(default=None, ge=0)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/infer")
@app.post("/predict")
def predict(passenger: Passenger) -> dict:

    row = pd.DataFrame([passenger.model_dump()])

    row["Age"] = pd.to_numeric(
        row["Age"],
        errors="coerce"
    ).astype(float)

    class_index = list(model.classes_).index(1)

    probability = float(
        model.predict_proba(row)[0][class_index]
    )

    return {
        "model_version": MODEL_VERSION,
        "variant": "titanic",
        "survival_probability": round(probability, 4),
        "survived": bool(probability >= 0.5)
    }