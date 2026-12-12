from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_VERSION = "v3.0"

BASE_DIR = Path(__file__).resolve().parent

artifact = joblib.load(BASE_DIR / "model.pkl")
model = artifact["model"]
model_columns = artifact["columns"]
age_median = artifact["age_median"]

app = FastAPI(
    title="Titanic Inference API",
    version=MODEL_VERSION,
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


@app.post("/predict")
def predict(passenger: Passenger) -> dict:
    row = pd.DataFrame([passenger.model_dump()])

    row["Age"] = row["Age"].fillna(age_median)

    row = pd.get_dummies(
        row,
        columns=["Sex"],
        dtype=int,
    )

    row = row.reindex(
        columns=model_columns,
        fill_value=0,
    )

    class_index = list(model.classes_).index(1)
    probability = float(
        model.predict_proba(row)[0][class_index]
    )

    return {
        "model_version": MODEL_VERSION,
        "variant": "titanic",
        "survival_probability": round(probability, 4),
        "survived": bool(probability >= 0.5),
    }