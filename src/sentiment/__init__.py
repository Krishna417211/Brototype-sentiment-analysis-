"""Sentiment analysis package (converted from Sentiment_Analysis(Bro).ipynb).

The original notebook analysed Instagram comments in the following steps:
    1. Load comment CSVs and stack them into a single ``Text`` column.
    2. Clean each comment (strip @usernames, collapse whitespace, demojize).
    3. (Optional) translate Manglish -> English via an LLM.
    4. Score sentiment with VADER and bucket into positive/negative/neutral.

This package keeps the reproducible core of that pipeline: text cleaning
(step 2) and VADER sentiment scoring (step 4). The LLM translation step is
optional and lives in :mod:`sentiment.pipeline` behind an env-var API key.
"""

from sentiment.model import SentimentModel, Label

__all__ = ["SentimentModel", "Label"]
