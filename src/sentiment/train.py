"""'Training' entry point.

VADER is lexicon-based, so there is nothing to fit and no weights to learn.
This script therefore does not train anything -- it validates the pipeline on
the built-in sample and writes a small metadata artifact
(``artifacts/model_info.json``) that the API serves from ``/model/info`` and
that documents thresholds + versions. Running it is optional; the API works
without it.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sentiment.data import load_sample
from sentiment.model import NEG_THRESHOLD, POS_THRESHOLD, SentimentModel

ARTIFACT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model_info.json"


def build_model_info() -> dict:
    model = SentimentModel()
    sample = load_sample()
    preds = model.predict_many(sample)
    dist = Counter(p.label.value for p in preds)

    from importlib.metadata import PackageNotFoundError, version

    try:
        lib_version = version("vaderSentiment")
    except PackageNotFoundError:  # pragma: no cover
        lib_version = "unknown"

    return {
        "name": "vader-sentiment",
        "type": "lexicon-based (rule-based)",
        "library": "vaderSentiment",
        "library_version": lib_version,
        "labels": ["positive", "negative", "neutral"],
        "thresholds": {"positive_gte": POS_THRESHOLD, "negative_lte": NEG_THRESHOLD},
        "training_required": False,
        "note": "VADER uses a fixed lexicon; no training/artifact download needed.",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sample_distribution": dict(dist),
    }


def main() -> None:
    info = build_model_info()
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(info, indent=2))
    print(f"Wrote {ARTIFACT_PATH}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
