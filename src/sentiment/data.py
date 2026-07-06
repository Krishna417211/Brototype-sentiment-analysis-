"""Dataset helpers (notebook cells 1-6).

The notebook read Instagram comment-export CSVs and stacked their
``Comment Text`` columns into a single ``Text`` series. Those private export
files are not redistributable, so this module (a) reads any CSV with a
comment column when you have one, and (b) ships a small built-in sample so the
API and tests work out of the box for a stranger.
"""

from __future__ import annotations

from pathlib import Path

# A small, self-contained sample so the service is demonstrable with no
# external dataset. These are synthetic example comments, not real user data.
SAMPLE_COMMENTS: list[str] = [
    "@brototype this course is absolutely amazing, learned so much!",
    "Worst experience ever, complete waste of money and time.",
    "The class starts at 5pm on Monday.",
    "Loved the mentors here, super helpful and friendly 🔥",
    "Terrible support, nobody responded to my queries.",
    "It was okay, nothing special but not bad either.",
]

_COMMENT_COLUMNS = ["Comment Text", "comment", "text", "Text"]


def load_comments_csv(path: str | Path) -> list[str]:
    """Load a comment column from a CSV, matching the notebook's format.

    Tries the known comment-column names in order. Requires ``pandas``.
    """
    import pandas as pd

    df = pd.read_csv(path)
    for col in _COMMENT_COLUMNS:
        if col in df.columns:
            return df[col].dropna().astype(str).tolist()
    raise ValueError(
        f"No comment column found in {path}. Expected one of {_COMMENT_COLUMNS}, "
        f"got {list(df.columns)}"
    )


def load_sample() -> list[str]:
    """Return the built-in sample comments."""
    return list(SAMPLE_COMMENTS)
