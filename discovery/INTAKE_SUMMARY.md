# Intake Summary — renuity-ml-features

**Path:** A — Custodian-Led Extraction  
**Session F disposition:** SPARSE STUB (no data layer present)  
**Canonical layer boundary:** N/A  
**Date captured:** 2026-05-04

---

## 1. System Name

`renuity-ml-features`

---

## 2. Origin

Extracted from the ML pipeline and API codebase to resolve train/serve feature engineering drift. Prior to extraction, feature logic was duplicated or diverged between the ML training pipeline and the Global Model API serving path; this package establishes a single canonical implementation shared by both consumers.

---

## 3. Architecture

Standalone Python package hosted on Azure Artifacts. Installable via `pip install -e .` (editable) or as a versioned artifact.

Three public exports surface through `renuity_ml_features.pipeline`:

| Export | Purpose |
|---|---|
| `transform_batch(df)` | pandas DataFrame in → enriched DataFrame out; the single source of truth for all feature engineering |
| `record_to_dict(row)` | Converts `out.iloc[0]` to a JSON-safe dict; replaces `nan`/`pd.NA` with `None` |
| `preprocess_raw_dataset(df)` | Upstream preprocessing step consumed by the ML pipeline before `transform_batch` |

All feature logic is centralised in `pipeline/batch.py`. There is no separate data access layer.

---

## 4. Known Components

| Component | Location | Role |
|---|---|---|
| `transform_batch` | `pipeline/batch.py` | Core batch transform; all feature columns written here |
| `record_to_dict` | `pipeline/__init__.py` | Single-row dict serialisation for API response path |
| `preprocess_raw_dataset` | `pipeline/batch.py` | Raw dataset normalisation; ML pipeline entry point |
| `constants.py` | `renuity_ml_features/constants.py` | Internal; all magic numbers and patterns (credit score regex, rating thresholds, state→timezone mappings for all 50 US states) |
| datetime features | `pipeline/batch.py` | `submission_local_hour`, `day_of_week`; covered by `tests/unit/test_datetime.py` |
| geo features | `pipeline/batch.py` | `zip_match`, `city_match`, `distance_from_zip_centroid_km`, `zip_timezone`, `timezone_match`, `is_non_us_timezone`; covered by `tests/unit/test_geo.py` |
| credit features | `pipeline/batch.py` | `experian_creditscore`, `versium_creditscore`, `versium_creditrating`; covered by `tests/unit/test_credit.py` |
| domain/email features | `pipeline/batch.py` | `page_root_domain`, `email_match`; covered by `tests/unit/test_domain.py` |
| match features | `pipeline/batch.py` | `first_name_match`, `zip_match`, `city_match`, `email_match`; covered by `tests/unit/test_match_features.py` |
| user-agent features | `pipeline/batch.py` | `device_type`, `os_name`, `os_version`, `device_model`, `browser_name`, `browser_version`, `is_in_app_browser`, `is_facebook`, `is_instagram`, `is_webview`, `app_source`; covered by `tests/unit/test_user_agent.py` |
| comment features | `pipeline/batch.py` | `commentlength`, `commentpresent`; covered by `tests/unit/test_comments.py` |
| company name features | `pipeline/batch.py` | Covered by `tests/unit/test_company_name.py` |
| timezone features | `pipeline/batch.py` | Covered by `tests/unit/test_timezone.py` |
| preprocess features | `pipeline/batch.py` | Covered by `tests/unit/test_preprocess.py` |
| google IDs features | `pipeline/batch.py` | Covered by `tests/unit/test_google_ids.py` |

**Removed in 1.0.x (no longer present):**
- `transformations/` module directory
- `pipeline/record.py`
- `[ml]` extras group
- `CAMEL_TO_SNAKE` constant

---

## 5. External Dependencies

| Dependency | Usage | Notes |
|---|---|---|
| `pandas` | Core DataFrame operations throughout `transform_batch` | Base dependency |
| `numpy` | Numeric operations | Base dependency |
| `pgeocode` | `pgeocode.Nominatim` — ZIP code centroid lookups for geo features | **Network-capable**; performs network or disk I/O on first use; sits in the hot path of `transform_batch` |
| `timezonefinder` | `TimezoneFinder` — resolves lat/lon to IANA timezone string | Disk I/O on instantiation; instantiated as a lazy module-level singleton `_TF` to avoid repeated startup cost |

---

## 6. Known Pain Points

| # | Pain Point | Detail |
|---|---|---|
| 1 | Parity integration test sparse | `tests/integration/test_parity.py` is present as a `.pyc` only; source not in working tree. Smoke-test coverage of the full pipeline is therefore not reviewable or runnable from source. |
| 2 | No coverage configuration | No `pytest.ini`, `setup.cfg [tool:pytest]`, or `pyproject.toml` coverage section found. Coverage thresholds and exclusions are undefined. |
| 3 | `pgeocode` network call in hot path | `pgeocode.Nominatim` may issue a network request on first instantiation (dataset download). This is exercised on every invocation of `transform_batch` unless the dataset is pre-cached, creating latency risk in the API serving path. |
| 4 | Version alignment across consumers unconfirmed | It is not confirmed that the ML pipeline and Global Model API pin or float the same version of this package. Drift between consumer-pinned versions would reintroduce the original train/serve skew. |
| 5 | `record_to_dict` selection scope undocumented | It is not documented which columns `record_to_dict` selects or omits when converting a row to a dict. The full set of returned keys relative to the 29 output columns of `transform_batch` is NOT DETERMINABLE from available sources. |

---

## 7. Version

**Current:** `1.0.6`

**History summary:**

| Range | Notable change |
|---|---|
| `0.3.0` | Last version before major bump |
| `1.0.0` | Major bump; removed `CAMEL_TO_SNAKE`, `transformations/` modules, `pipeline/record.py`, and `[ml]` extras group |
| `1.0.2` | Removed dead files; fixed single-row dtype crash |
| `1.0.6` | Current release |

---

## 8. Consumers

| Consumer | Exports Used | Integration Pattern |
|---|---|---|
| **ML pipeline** | `transform_batch`, `preprocess_raw_dataset` | Loads CSV with snake_case columns → calls `transform_batch(df)` → calls `preprocess_raw_dataset(df)` → operates on type-cast enriched DataFrame directly |
| **Global Model API** | `transform_batch`, `record_to_dict` | Receives dict with snake_case keys → wraps in 1-row DataFrame → calls `transform_batch(df)` → calls `record_to_dict(out.iloc[0])` → returns JSON-safe dict in API response |

---

## Output Columns (29 total, produced by `transform_batch`)

`submission_local_hour`, `day_of_week`, `zip_match`, `city_match`, `email_match`, `first_name_match`, `months_since_phone_linked`, `distance_from_zip_centroid_km`, `page_root_domain`, `timezone_match`, `is_non_us_timezone`, `zip_timezone`, `device_type`, `os_name`, `os_version`, `device_model`, `app_source`, `is_in_app_browser`, `is_facebook`, `is_instagram`, `is_webview`, `browser_name`, `browser_version`, `browser_language`, `commentlength`, `commentpresent`, `experian_creditscore`, `versium_creditscore`, `versium_creditrating`
