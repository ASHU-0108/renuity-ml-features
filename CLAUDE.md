# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Installation

Both teams use the same install — pandas, numpy, and pgeocode are base dependencies:

```bash
pip install -e .
```

## Running Examples

```bash
python parity_check.py   # Runs 4-row sample through transform_batch, validates output values
```

There are no automated tests configured. `parity_check.py` serves as an integration smoke test.

## Architecture

This is a feature engineering library for Renuity ML Lead Scoring. All feature logic lives in a single canonical function:

- **`pipeline/batch.py`**: `transform_batch(df)` — pandas DataFrame in, enriched DataFrame out. Both teams call this same function.
  - **ML team**: loads CSV (snake_case columns) → calls `transform_batch(df)` directly
  - **API team**: receives dict with snake_case keys → wraps in 1-row DataFrame → calls `transform_batch` → extracts result via `record_to_dict(out.iloc[0])`

### Key Layers

**`constants.py`** — All magic numbers and patterns: credit score regex, rating thresholds, state→timezone mappings for all 50 US states.

**`pipeline/batch.py`** — The single source of truth for all feature engineering. Adding a new feature means adding it here only.

**`pipeline/__init__.py`** — Exports `transform_batch` and `record_to_dict`.

- `record_to_dict(row)` — converts `out.iloc[0]` to a JSON-safe dict (replaces `nan`/`pd.NA` with `None`)

### Output Columns (29 total)

`submission_local_hour`, `day_of_week`, `zip_match`, `city_match`, `email_match`, `first_name_match`, `months_since_phone_linked`, `distance_from_zip_centroid_km`, `page_root_domain`, `timezone_match`, `is_non_us_timezone`, `zip_timezone`, `device_type`, `os_name`, `os_version`, `device_model`, `app_source`, `is_in_app_browser`, `is_facebook`, `is_instagram`, `is_webview`, `browser_name`, `browser_version`, `browser_language`, `commentlength`, `commentpresent`, `experian_creditscore`, `versium_creditscore`, `versium_creditrating`
