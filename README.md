# Brototype Sentiment Analysis API

A runnable **FastAPI** service that scores social-media comments as
**positive / negative / neutral**, converted from the original
`Sentiment_Analysis(Bro).ipynb` notebook.

The notebook analysed exported Instagram comments in four steps: load the CSVs,
clean the text (strip @usernames, collapse whitespace, demojize), optionally
translate code-mixed *Manglish* to English with an LLM, then score sentiment
with **VADER**. This service exposes the reproducible core of that pipeline —
cleaning + VADER scoring — behind a REST API with interactive docs.

> The original notebook is preserved untouched at
> [`Sentiment_Analysis(Bro).ipynb`](./Sentiment_Analysis%28Bro%29.ipynb).

---

## Quickstart

```bash
# 1. install (also installs the local `sentiment` + `app` packages via -e .)
pip install -r requirements.txt

# 2. run the API
uvicorn app.main:app --reload

# 3. open the interactive Swagger docs
#    http://127.0.0.1:8000/docs
```

No dataset download and **no training step** are required — VADER is
lexicon-based (see [Model](#model--dataset)). Everything works straight after
`pip install`.

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

Run the notebook flow as a plain script:

```bash
python notebooks/sentiment_analysis_pipeline.py            # built-in sample
python notebooks/sentiment_analysis_pipeline.py mydata.csv # your own CSV
```

---

## Endpoints

| Method | Path             | Description                                              |
|--------|------------------|----------------------------------------------------------|
| GET    | `/health`        | Liveness check.                                          |
| GET    | `/model/info`    | Model name, type, library version, thresholds.           |
| POST   | `/predict`       | Score a single comment.                                  |
| POST   | `/predict/batch` | Score many comments + return a positive/negative/neutral summary. |
| GET    | `/docs`          | Interactive Swagger UI.                                  |

### curl

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"@brototype this course is amazing, loved it! 🔥"}'
```

```json
{
  "text": "@brototype this course is amazing, loved it! 🔥",
  "cleaned": "this course is amazing, loved it! :fire:",
  "label": "positive",
  "scores": {"compound": 0.7644, "pos": 0.555, "neg": 0.167, "neu": 0.278}
}
```

Batch:

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H 'Content-Type: application/json' \
  -d '{"texts":["Amazing mentors!","Worst support ever.","Class is at 5pm"]}'
```

### Python

```python
import requests

r = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"text": "worst experience ever, waste of money"},
)
print(r.json()["label"])  # -> "negative"
```

---

## Model & dataset

**Model — VADER** (`vaderSentiment`). VADER is a rule/lexicon-based sentiment
analyzer tuned for English social-media text. Each comment is cleaned, scored,
and bucketed using the notebook's own thresholds:

| compound score | label     |
|----------------|-----------|
| `>= 0.05`      | positive  |
| `<= -0.05`     | negative  |
| in between     | neutral   |

Because VADER uses a fixed lexicon, **there is nothing to train and no model
artifact to download** — `pip install` is sufficient. Running
`python -m sentiment.train` does not train anything; it just (re)writes
[`artifacts/model_info.json`](./artifacts/model_info.json), a small metadata
card served at `/model/info`. That file is committed so the endpoint works out
of the box.

**Dataset.** The notebook used private Instagram comment-export CSVs
(`IGCommentsExport_*.csv`) that are not redistributable and are **not** included
here. The service instead ships a small **synthetic** sample
(`src/sentiment/data.py`) so it is demonstrable immediately, and
`load_comments_csv()` will read any CSV that has a `Comment Text` / `text`
column if you supply your own.

---

## Honest notes & caveats

Please read these — they are real limitations, not marketing.

- **No training = no data leakage.** Nothing is fit on any labelled data, so
  there is no train/test contamination to worry about. The flip side is there
  are **no accuracy metrics** for this repo — VADER's quality is inherited from
  its general-purpose lexicon, not measured on Brototype comments.
- **VADER is English-only.** The original comments were largely *Manglish*
  (Malayalam written in Latin script). VADER cannot understand those; the
  notebook worked around this by translating to English with Google Gemini
  first. **That translation step is optional here** and lives in
  `sentiment.pipeline.translate_to_english`, which requires the
  `google-genai` package and a `GEMINI_API_KEY` environment variable. Without
  translation, non-English comments will mostly score as `neutral`.
- **Emoji help, sarcasm hurts.** Emoji are demojized so VADER can read them,
  which helps. Sarcasm, slang, and mixed-language text remain weak spots.
- **Security:** the original notebook contained a **hardcoded Gemini API key**
  and a broken transliteration cell. Both were removed during conversion — the
  key is now read from the environment. If that key was ever real, **rotate it**,
  since it is visible in the notebook's git history.

---

## Project layout

```
.
├── app/                         # FastAPI service
│   ├── main.py                  #   endpoints
│   └── schemas.py               #   Pydantic request/response models
├── src/sentiment/               # reusable package (converted notebook logic)
│   ├── data.py                  #   CSV loading + built-in sample
│   ├── pipeline.py              #   text cleaning (+ optional LLM translate)
│   ├── model.py                 #   VADER wrapper + thresholds
│   └── train.py                 #   writes model_info.json (no real training)
├── notebooks/
│   └── sentiment_analysis_pipeline.py   # clean importable notebook conversion
├── artifacts/model_info.json    # committed model metadata (served at /model/info)
├── tests/test_api.py            # end-to-end API tests
├── Sentiment_Analysis(Bro).ipynb        # ORIGINAL notebook (untouched)
├── requirements.txt
└── pyproject.toml
```
