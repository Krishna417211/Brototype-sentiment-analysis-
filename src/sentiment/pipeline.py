"""Text-cleaning pipeline extracted from the notebook.

Mirrors notebook cells 7, 8 and 10:
    * remove @usernames
    * collapse newlines / repeated whitespace
    * demojize emoji to their ``:text:`` names so VADER can read them
"""

from __future__ import annotations

import re

try:
    import emoji

    _HAS_EMOJI = True
except Exception:  # pragma: no cover - emoji is a pinned dependency
    _HAS_EMOJI = False

_USERNAME_RE = re.compile(r"@[\w\._]+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Clean a single comment the same way the notebook did.

    >>> clean_text("@someone this is  amazing!\\n love it")
    'this is amazing! love it'
    """
    text = _USERNAME_RE.sub("", text)
    text = text.replace("\n", " ").strip()
    text = _WHITESPACE_RE.sub(" ", text)
    if _HAS_EMOJI:
        text = emoji.demojize(text)
    return text.strip()


def clean_many(texts: list[str]) -> list[str]:
    """Clean a list of comments, mirroring the notebook's loops."""
    return [clean_text(t) for t in texts]


# --- Optional LLM translation (notebook cell 14) ---------------------------
# The original notebook translated Manglish comments to English with Google
# Gemini. That step is optional and requires a GEMINI_API_KEY env var. It is
# NOT needed for the /predict endpoints below; VADER scores the cleaned text
# directly. The notebook hardcoded an API key inline -- never do that; this
# version reads it from the environment instead.

def translate_to_english(texts: list[str], model: str = "gemini-2.5-flash-lite") -> list[str]:
    """Optionally translate non-English comments to English via Gemini.

    Requires the ``google-genai`` package and a ``GEMINI_API_KEY`` env var.
    Raises ``RuntimeError`` if either is missing. This is intentionally not a
    dependency of the API service.
    """
    import json
    import os

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("google-genai is not installed (pip install google-genai)") from exc

    client = genai.Client(api_key=api_key)
    prompt = "Convert this list of comments into a JSON array of clean English strings:\n" + str(texts)
    response = client.models.generate_content(
        model=model,
        config={
            "system_instruction": "You are an expert translator. Return ONLY a valid JSON list of strings.",
            "response_mime_type": "application/json",
            "temperature": 0,
        },
        contents=prompt,
    )
    return json.loads(response.text)
