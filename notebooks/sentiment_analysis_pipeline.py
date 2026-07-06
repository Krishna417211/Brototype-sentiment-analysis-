"""Clean, importable conversion of ``Sentiment_Analysis(Bro).ipynb``.

This is the notebook's end-to-end flow rewritten as a runnable script that
uses the refactored :mod:`sentiment` package. The original ``.ipynb`` is kept
untouched in the repo root for reference.

Differences from the raw notebook (all documented in the README):
    * Colab-only ``pip install`` cells are removed (see requirements.txt).
    * The hardcoded Gemini API key is removed; translation reads GEMINI_API_KEY
      from the environment and is optional.
    * The broken transliteration cell (``if`` with no condition) is dropped.
    * Reads a CSV if you pass one, otherwise runs on the built-in sample.

Run:
    python notebooks/sentiment_analysis_pipeline.py            # uses sample
    python notebooks/sentiment_analysis_pipeline.py path.csv   # uses your CSV
"""

from __future__ import annotations

import sys
from collections import Counter

from sentiment.data import load_comments_csv, load_sample
from sentiment.model import SentimentModel


def run(csv_path: str | None = None) -> None:
    # 1. Load comments (notebook cells 1-6).
    if csv_path:
        comments = load_comments_csv(csv_path)
    else:
        comments = load_sample()
    print(f"Loaded {len(comments)} comments")

    # 2. Clean + 3. score with VADER (notebook cells 7-17). Cleaning happens
    #    inside SentimentModel.predict.
    model = SentimentModel()
    preds = model.predict_many(comments)

    # 4. Bucket + report (notebook cells 18-19; pie chart omitted for CLI).
    dist = Counter(p.label.value for p in preds)
    for p in preds:
        print(f"[{p.label.value:>8}] {p.compound:+.3f}  {p.cleaned}")
    print("\nSummary:", dict(dist))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
