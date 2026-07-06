"""FastAPI service wrapping the notebook's VADER sentiment pipeline.

Run with:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from collections import Counter

from fastapi import FastAPI

from sentiment.model import POS_THRESHOLD, NEG_THRESHOLD, get_model
from sentiment.train import build_model_info

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    BatchSummary,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    Scores,
)

app = FastAPI(
    title="Brototype Sentiment Analysis API",
    description=(
        "VADER-based sentiment analysis for social-media comments, converted "
        "from Sentiment_Analysis(Bro).ipynb. Scores text as positive / "
        "negative / neutral."
    ),
    version="1.0.0",
)


def _to_response(pred) -> PredictResponse:
    return PredictResponse(
        text=pred.text,
        cleaned=pred.cleaned,
        label=pred.label,
        scores=Scores(compound=pred.compound, pos=pred.pos, neg=pred.neg, neu=pred.neu),
    )


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=True)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["ops"])
def model_info() -> ModelInfoResponse:
    info = build_model_info()
    return ModelInfoResponse(
        name=info["name"],
        type=info["type"],
        library=info["library"],
        library_version=info["library_version"],
        labels=info["labels"],
        thresholds=info["thresholds"],
        training_required=info["training_required"],
        note=info["note"],
    )


@app.post("/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest) -> PredictResponse:
    pred = get_model().predict(req.text, clean=req.clean)
    return _to_response(pred)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["predict"])
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    preds = get_model().predict_many(req.texts, clean=req.clean)
    results = [_to_response(p) for p in preds]
    dist = Counter(p.label.value for p in preds)
    summary = BatchSummary(
        positive=dist.get("positive", 0),
        negative=dist.get("negative", 0),
        neutral=dist.get("neutral", 0),
    )
    return BatchPredictResponse(results=results, summary=summary)


@app.get("/", include_in_schema=False)
def root():
    return {"service": "Brototype Sentiment Analysis API", "docs": "/docs"}
