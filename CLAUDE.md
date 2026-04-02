# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Installation

```bash
pip install -e .           # API team (minimal deps: tldextract, tzdata)
pip install -e ".[ml]"     # ML team (adds pandas, numpy)
```

## Running Examples

```bash
python score.py   # Runs dummy data through both API and ML pipelines, validates parity
```

There are no automated tests configured. `score.py` serves as an integration smoke test.

## Architecture

This is a feature engineering library for Renuity ML Lead Scoring. Its central design constraint is **100% parity** between two execution modes:

- **API team** (`pipeline/record.py`): `transform_record(record_dict, lookups, question_mapping)` — pure Python, single dict in, enriched dict out, no pandas dependency.
- **ML team** (`pipeline/batch.py`): `transform_batch(df)` — pandas DataFrame in, enriched DataFrame out.

Both pipelines call the same transformation functions from `transformations/`, which support a `mode` parameter:

- `mode="scalar"` → single Python values (API)
- `mode="vectorized"` → pandas Series/DataFrame (ML)
- `mode="auto"` → detects input type via `_utils._is_pandas_series()`

### Key Layers

**`contracts/schema.py`** — Agreed input/output field names. `INPUT_FIELDS` (31 fields) and `OUTPUT_FIELDS` (22 fields) are the authoritative contract between teams. API uses CamelCase field names; ML uses lowercase.

**`constants.py`** — All magic numbers and patterns live here: credit score regex, rating thresholds (A–E), backfill ranges per rating, state→timezone mappings for all 50 US states.

**`transformations/`** — Eight independent modules. Each module is pure transformation logic with no side effects:

- `credit.py` — Experian/Versium score extraction, ZIP matching, Trestle identity matching, rating mapping (A/B/C/D/E), score backfill
- `geo.py` — Haversine distance (TrustedForm vs ZIP coordinates), US timezone normalization/matching
- `user_agent.py` — Device type, OS, browser, app source (Facebook/Instagram/TikTok/etc.), in-app browser flag
- `datetime.py` — Submission hour (UTC→local via state timezone), months since phone link
- `text.py` — eTLD+1 domain extraction via `tldextract`
- `comments.py` — Comment length, real-comment presence (filters default template strings)
- `questions.py` — Maps `{question, answer}` pairs to standardized field names
- `_utils.py` — `_is_pandas_series()`, `_check_mode()`, `_is_missing()` (handles None, NaN, `"nan"` strings)

**`pipeline/`** — Orchestrators that call transformations in sequence. Adding a new feature means: (1) add to a transformation module, (2) call it in both `record.py` and `batch.py`, (3) add output field to `contracts/schema.py`.

### Dependency Isolation

`_utils._is_pandas_series()` uses `type(x).__name__` to detect pandas types **without importing pandas**. This keeps the API-team install lightweight. Never add a top-level `import pandas` outside the `[ml]` optional code paths.
