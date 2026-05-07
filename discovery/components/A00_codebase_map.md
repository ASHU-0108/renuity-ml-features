## A00 — Codebase Map
Produced by: BCE Stage 2 Session A0 (CC)
Date: 2026-05-04

Source: renuity-ml-features — v1.0.6
Path: A — Custodian-Led Extraction
Intake anchor: discovery/INTAKE_SUMMARY.md (committed 2026-05-04)

Exclusions applied: .git/, __pycache__/, build/, dist/, venv/, .venv/, *.egg-info/, .pytest_cache/

---

### / (repository root)

- `.gitignore` — Git ignore rules; excludes venv, .venv, __pycache__, *.pyc, *.egg-info, dist, build, and IDE artefacts
- `.claude/settings.json` — Claude Code project-level tool permission settings
- `.claude/settings.local.json` — Local (gitignored) Claude Code settings override; not committed
- `.vscode/settings.json` — VS Code workspace settings (Python interpreter path, test discovery config)
- `CHANGELOG.md` — Version history for the package; records all releases from initial commit through current v1.0.6
- `CLAUDE.md` — Claude Code project instructions and architecture guide; canonical reference for install, test, and module layout
- `README.md` — Package documentation and consumer usage guide
- `bce_core.md` — BCE Core Skill methodology document v2.2 (proprietary DataGrokr framework); governs this extraction process
- `global_raw_data_1k.csv` — Sample raw lead dataset (1,000 rows); used for local smoke-testing and parity validation
- `ml-team-feature-eng.py` — Original Azure ML pipeline data preprocessing component; pre-extraction source from which `pipeline/batch.py` was derived; contains `preprocessing_ap_data`, `preprocess_raw_dataset`, `backfill_credit_scores`, `get_dataset`, `create_mltable`, and Azure ML orchestration (`main`); depends on Azure SDK, MLflow, and internal `utils` not present in this repo
- `parity_check.py` — Integration smoke test; runs 4-row sample through `transform_batch`, asserts known output values, and reports wall-clock time; serves as the only runnable integration check in this repo
- `setup.py` — Package metadata and dependency declarations; installs tldextract, tzdata, timezonefinder, pandas, numpy, pgeocode as base deps; exposes `[dev]` extras with pytest

---

### renuity_ml_features/

- `__init__.py` — Package root; declares `__version__ = "1.0.6"`; no public symbols re-exported at this level

---

### renuity_ml_features/pipeline/

- `__init__.py` — Public API module; re-exports `transform_batch` and `preprocess_raw_dataset` from `batch.py`; implements `record_to_dict(row)` — converts `out.iloc[0]` to a JSON-safe dict by replacing `float nan` and `pd.NA` with `None`; `__all__` declares all three public exports
- `batch.py` — Single canonical feature engineering implementation; exports `transform_batch(df)` (pandas DataFrame in → 29-column enriched DataFrame out) and `preprocess_raw_dataset(df)` (post-transform normalisation for ML training path); all feature logic lives here: match features, datetime/timezone features, domain extraction, user-agent parsing (12 columns), geo features (haversine distance, zip timezone, timezone match), Google ID string cleanup, comment features, credit score extraction; imports `constants` module for regex patterns and lookup tables; holds lazy module-level `_TF` singleton for `TimezoneFinder`

---

### renuity_ml_features/ (top-level package file)

- `constants.py` — All shared constants: compiled regex patterns for credit score extraction (`RE_EXP_SCORE`, `RE_VER_SCORE`, `RE_DEBUG_ZIP`), `NO_COMMENT_TEXT` default comment sentinel, `STATE_TZ` dict mapping all 50 US states + DC to IANA timezone strings, `US_TIMEZONES` set derived from `STATE_TZ`

---

### tests/

- `__init__.py` — Test package namespace marker (empty)
- `conftest.py` — Shared pytest fixtures; defines session-scoped `sample_df` fixture — a 4-row DataFrame covering: TX mobile Facebook/iPhone lead (all fields populated), CA desktop Chrome/Windows lead (non-US TrustedForm timezone, city mismatch), NY date-only timestamp with Instagram/Samsung Android UA, fully null row for missing-value handling; defines three UA string constants reused across unit tests

---

### tests/integration/

- `__init__.py` — Integration test package namespace marker (empty)

  Note: `test_parity.py` source is absent from working tree (deleted; appears in git status as ` D tests/integration/test_parity.py`). Only a compiled `.pyc` exists in `__pycache__/`. No integration test is runnable from source. See INTAKE_SUMMARY.md Pain Point #1.

---

### tests/unit/

- `__init__.py` — Unit test package namespace marker (empty)
- `test_comments.py` — Tests for `commentlength` and `commentpresent` features; covers empty string, default boilerplate text, and null inputs
- `test_company_name.py` — Tests for company_name column handling within `transform_batch`
- `test_credit.py` — Tests for `experian_creditscore`, `versium_creditscore`, and `versium_creditrating` extraction from `azure_credit_filter_v_20_debug` debug string
- `test_datetime.py` — Tests for `submission_local_hour` (local-hour derivation with IANA TZ, date-only → -1 sentinel) and `day_of_week` features
- `test_domain.py` — Tests for `page_root_domain` extraction from `trustedform_page_url` via `tldextract`
- `test_geo.py` — Tests for geo feature group: `distance_from_zip_centroid_km` (haversine), `zip_timezone`, `timezone_match`, `is_non_us_timezone`
- `test_google_ids.py` — Tests for Google ID columns (`google_ad_group_id`, `google_adwords_id`, `google_creative_id`, `google_form_id`): float-to-clean-string conversion
- `test_match_features.py` — Tests for `zip_match`, `city_match`, `email_match`, `first_name_match`; covers ZIP+4 normalisation, case-insensitive comparison, and null propagation
- `test_preprocess.py` — Tests for `preprocess_raw_dataset`: boolean normalisation, numeric coercion, categorical string typing
- `test_timezone.py` — Tests for timezone feature derivation path (supplements `test_geo.py` with additional timezone-specific cases)
- `test_user_agent.py` — Tests for all 12 user-agent-derived columns: `device_type`, `os_name`, `os_version`, `device_model`, `app_source`, `is_in_app_browser`, `is_facebook`, `is_instagram`, `is_webview`, `browser_name`, `browser_version`, `browser_language`

---

## Engineer Review Gate

A00 is complete. Before Sessions A–E begin, an engineer must:

1. Review this map against `discovery/INTAKE_SUMMARY.md` and confirm the file inventory is complete and all paths are accurate.
2. Confirm that `ml-team-feature-eng.py` is correctly characterised as the pre-extraction source (not a live consumer of this package) and does not need to be included in topology extraction scope.
3. Note the absent `tests/integration/test_parity.py` source (Pain Point #1 in INTAKE_SUMMARY.md) — confirm whether the .pyc is the only surviving copy or if it exists elsewhere (e.g. in the ML pipeline repo).
4. Sign off before Session A (topology extraction) begins.

Do not proceed to Session A without confirming engineer review.
