from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor" / "preprocessor.pkl"
SELECTOR_PATH = PROJECT_ROOT / "models" / "feature_selector" / "selector.pkl"
LABEL_ENCODER_PATH = PROJECT_ROOT / "models" / "preprocessor" / "label_encoder.pkl"
SELECTED_COLUMNS_PATH = PROJECT_ROOT / "models" / "feature_selector" / "selected_columns.pkl"
FINAL_MODEL_PATH = PROJECT_ROOT / "models" / "final" / "final_model.pkl"
FRONTEND_PATH = PROJECT_ROOT / "api" / "static" / "index.html"

INPUT_COLUMNS = [
    "Marketing expense",
    "Production expense",
    "Multiplex coverage",
    "Budget",
    "Movie_length",
    "Lead_ Actor_Rating",
    "Lead_Actress_rating",
    "Director_rating",
    "Producer_rating",
    "Critic_rating",
    "Trailer_views",
    "3D_available",
    "Time_taken",
    "Twitter_hastags",
    "Genre",
    "Avg_age_actors",
    "Num_multiplex",
    "Collection",
]

TRANSFORMED_COLUMNS = [
    "Marketing expense",
    "Production expense",
    "Multiplex coverage",
    "Budget",
    "Movie_length",
    "Lead_ Actor_Rating",
    "Lead_Actress_rating",
    "Director_rating",
    "Producer_rating",
    "Critic_rating",
    "Trailer_views",
    "Time_taken",
    "Twitter_hastags",
    "Avg_age_actors",
    "Num_multiplex",
    "Collection",
    "3D_available_NO",
    "3D_available_YES",
    "Genre_Action",
    "Genre_Comedy",
    "Genre_Drama",
    "Genre_Thriller",
]


class MovieFeatures(BaseModel):
    marketing_expense: float = Field(alias="Marketing expense")
    production_expense: float = Field(alias="Production expense")
    multiplex_coverage: float = Field(alias="Multiplex coverage")
    budget: float = Field(alias="Budget")
    movie_length: float = Field(alias="Movie_length")
    lead_actor_rating: float = Field(alias="Lead_ Actor_Rating")
    lead_actress_rating: float = Field(alias="Lead_Actress_rating")
    director_rating: float = Field(alias="Director_rating")
    producer_rating: float = Field(alias="Producer_rating")
    critic_rating: float = Field(alias="Critic_rating")
    trailer_views: float = Field(alias="Trailer_views")
    three_d_available: str = Field(alias="3D_available")
    time_taken: float = Field(alias="Time_taken")
    twitter_hastags: float = Field(alias="Twitter_hastags")
    genre: str = Field(alias="Genre")
    avg_age_actors: float = Field(alias="Avg_age_actors")
    num_multiplex: float = Field(alias="Num_multiplex")
    collection: float = Field(alias="Collection")

    class Config:
        populate_by_name = True


class PredictionRequest(BaseModel):
    records: List[MovieFeatures]


def load_artifact(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    return joblib.load(path)


def load_pipeline_artifacts():
    return {
        "preprocessor": load_artifact(PREPROCESSOR_PATH),
        "selector": load_artifact(SELECTOR_PATH),
        "label_encoder": load_artifact(LABEL_ENCODER_PATH),
        "selected_columns": load_artifact(SELECTED_COLUMNS_PATH),
        "model": load_artifact(FINAL_MODEL_PATH),
    }


def records_to_dataframe(records: List[MovieFeatures]) -> pd.DataFrame:
    payload = [record.model_dump(by_alias=True) for record in records]
    input_df = pd.DataFrame(payload)
    return input_df[INPUT_COLUMNS]


def prepare_model_input(input_df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    transformed_array = artifacts["preprocessor"].transform(input_df)
    transformed_df = pd.DataFrame(transformed_array, columns=TRANSFORMED_COLUMNS, index=input_df.index)
    selected_array = artifacts["selector"].transform(transformed_df)
    selected_df = pd.DataFrame(selected_array, columns=artifacts["selected_columns"], index=input_df.index)
    return selected_df


def build_prediction_rows(model_input_df: pd.DataFrame, artifacts: dict) -> List[dict]:
    model = artifacts["model"]
    label_encoder = artifacts["label_encoder"]

    predicted_encoded = model.predict(model_input_df)
    predicted_labels = label_encoder.inverse_transform(np.asarray(predicted_encoded, dtype=int))

    probability_rows = None
    if hasattr(model, "predict_proba"):
        probability_rows = model.predict_proba(model_input_df)

    predictions = []
    for row_index, predicted_label in enumerate(predicted_labels):
        prediction_row = {
            "predicted_class": str(predicted_label),
        }
        if probability_rows is not None:
            row_probabilities = probability_rows[row_index]
            confidence = float(np.max(row_probabilities))
            class_probabilities = {
                str(class_name): float(probability)
                for class_name, probability in zip(label_encoder.classes_, row_probabilities)
            }
            prediction_row["confidence"] = confidence
            prediction_row["class_probabilities"] = class_probabilities
        predictions.append(prediction_row)
    return predictions


app = FastAPI(
    title="Ensemble Movie Classification API",
    version="1.0.0",
    description="Serves Oscar win predictions using the trained notebook artifacts.",
)


@app.on_event("startup")
def startup_event():
    app.state.artifacts = load_pipeline_artifacts()


@app.get("/")
def root():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return {
        "message": "Ensemble Movie Classification API is running.",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health():
    artifacts = getattr(app.state, "artifacts", None)
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Artifacts are not loaded.")
    return {
        "status": "ok",
        "artifacts_loaded": True,
        "model_path": str(FINAL_MODEL_PATH),
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    if not request.records:
        raise HTTPException(status_code=400, detail="At least one record is required.")

    artifacts = getattr(app.state, "artifacts", None)
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Artifacts are not loaded.")

    input_df = records_to_dataframe(request.records)
    model_input_df = prepare_model_input(input_df, artifacts)
    predictions = build_prediction_rows(model_input_df, artifacts)

    return {
        "record_count": len(predictions),
        "predictions": predictions,
    }
