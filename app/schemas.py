"""Pydantic request/response models for the sentiment API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from sentiment.model import Label


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Comment text to score")
    clean: bool = Field(True, description="Apply the notebook's cleaning (strip @users, demojize) first")

    model_config = {"json_schema_extra": {"examples": [{"text": "@brototype loved this course! 🔥", "clean": True}]}}


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=500, description="List of comments to score")
    clean: bool = Field(True, description="Apply cleaning to each comment first")

    model_config = {
        "json_schema_extra": {
            "examples": [{"texts": ["Amazing mentors!", "Worst support ever."], "clean": True}]
        }
    }


class Scores(BaseModel):
    compound: float
    pos: float
    neg: float
    neu: float


class PredictResponse(BaseModel):
    text: str
    cleaned: str
    label: Label
    scores: Scores


class BatchSummary(BaseModel):
    positive: int
    negative: int
    neutral: int


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    summary: BatchSummary


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    name: str
    type: str
    library: str
    library_version: str
    labels: list[str]
    thresholds: dict[str, float]
    training_required: bool
    note: str
