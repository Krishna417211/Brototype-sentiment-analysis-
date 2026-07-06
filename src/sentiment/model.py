"""VADER sentiment model wrapper (notebook cell 17).

VADER is a lexicon/rule-based sentiment analyzer that ships with the
``vaderSentiment`` package. There is no training step and no model file to
download -- the "model" is the lexicon bundled with the library. That is why
this repo can run straight after ``pip install`` with no artifact download.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sentiment.pipeline import clean_text

# Thresholds from the notebook (cell 17).
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


class Label(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral = "neutral"


@dataclass
class Prediction:
    text: str
    cleaned: str
    label: Label
    compound: float
    pos: float
    neg: float
    neu: float


class SentimentModel:
    """Thin wrapper around VADER matching the notebook's bucketing logic."""

    def __init__(self) -> None:
        self._analyzer = SentimentIntensityAnalyzer()

    @staticmethod
    def _label_for(compound: float) -> Label:
        if compound >= POS_THRESHOLD:
            return Label.positive
        if compound <= NEG_THRESHOLD:
            return Label.negative
        return Label.neutral

    def predict(self, text: str, clean: bool = True) -> Prediction:
        cleaned = clean_text(text) if clean else text
        scores = self._analyzer.polarity_scores(cleaned)
        compound = scores["compound"]
        return Prediction(
            text=text,
            cleaned=cleaned,
            label=self._label_for(compound),
            compound=compound,
            pos=scores["pos"],
            neg=scores["neg"],
            neu=scores["neu"],
        )

    def predict_many(self, texts: list[str], clean: bool = True) -> list[Prediction]:
        return [self.predict(t, clean=clean) for t in texts]


_MODEL: SentimentModel | None = None


def get_model() -> SentimentModel:
    """Return a process-wide singleton model (loaded once)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = SentimentModel()
    return _MODEL
