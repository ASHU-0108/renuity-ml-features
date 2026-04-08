# Changelog

## [1.0.2] - 2026-04-08

### Fixed
- `_vmatch` (city/email/first_name match) now uses `astype(str).where(notna())` instead of `.str` accessor directly — fixes crash when API team passes a single-row dict where trestle fields are null (pandas infers float dtype for all-NaN single-row columns)

## [1.0.1] - 2026-04-08

### Changed
- Removed `CAMEL_TO_SNAKE` / `API_TO_SNAKE` — API team now passes snake_case keys directly, same as ML team
- `pipeline/__init__.py` exports `transform_batch` and `record_to_dict` only

### Fixed
- `app_source` now returns `None` instead of string `"None"` for non-app-browser user agents
- `is_non_us_timezone` falls back to ZIP centroid timezone when `trustedform_time_zone` is null
- `browser_language` country code normalized to uppercase (`en_us` → `en_US`) for hyphen-format user agents

## [0.3.0] - 2026-04-08

### Changed
- Collapsed dual-mode architecture into a single canonical function `transform_batch(df)` — both API and ML teams call the same function with snake_case columns directly
- Removed `transformations/` modules, `pipeline/record.py`, `contracts/schema.py` — all logic lives in `pipeline/batch.py` only
- Removed `CAMEL_TO_SNAKE` — API team passes snake_case columns directly, same as ML team
- `pipeline/__init__.py` exports `transform_batch` and `record_to_dict` only
- `record_to_dict(row)` added for API team — converts `out.iloc[0]` to JSON-safe dict (`nan`/`pd.NA` → `None`)
- `setup.py`: pandas, numpy, pgeocode moved to base `install_requires` (both teams require them); removed `[ml]` extra

### Added
- `day_of_week` output column (0=Mon … 6=Sun)
- `submission_local_hour` now uses ZIP centroid timezone first, falls back to `STATE_TZ` map (handles multi-TZ states like TX, FL)
- ZIP centroid enrichment pre-step via `pgeocode` — fills missing `zip_codescom_lookup_latitude/longitude` before distance/timezone features
- `versium_creditrating` now extracts letter grade (A/B/C/D) from debug string via `-ver([A-D])` regex

### Fixed
- `app_source` now returns `None` (not string `"None"`) for non-app-browser user agents
- `is_non_us_timezone` falls back to ZIP centroid-derived timezone when `trustedform_time_zone` is null
- `browser_language` country code normalized to uppercase (e.g. `en_us` → `en_US`) for hyphen-format user agents
- `device_type`, `os_name`, `browser_name` now return `None` when `trustedform_user_agent` is null
- `is_webview` uses `; wv` token only — Facebook in-app browser no longer classified as WebView
- `browser_language` upgraded to 4-level priority: FBLC tag → Instagram semicolon tag → underscore format → hyphen format

## [0.2.0] - 2026-04-01

### Changed
- `constants.py`: timezone map switched to `America/*` format; removed `TZ_RULES`, credit rating/backfill constants
- `credit.py`: `azure_zip_match` → `zip_match`; Trestle match outputs renamed; added `versium_creditrating`
- `datetime.py`: multi-format timestamp parsing (DD-MM-YYYY, Unix ms/s, ISO8601); date-only → -1
- `geo.py`: ZIP timezone via `timezonefinder`; returns `timezone_match`, `is_non_us_timezone`, `zip_timezone`
- `user_agent.py`: expanded to 12 output columns; added `os_version`, `device_model`, `is_facebook`, `is_instagram`, `is_webview`, `browser_version`, `browser_language`
- `setup.py`: bumped to 0.2.0; added `timezonefinder`; added `pgeocode` to `[ml]` extras

### Added
- `geo.py`: `enrich_zip_centroids` — fills missing ZIP centroid lat/lon via `pgeocode`
- `transformations/google_ids.py`: `convert_google_ids` — normalises Google ID float→string artefacts

## [0.1.0] - 2026-03-11

### Added
- Initial release — dual-mode transformation functions in `transformations/`
- `pipeline/record.py` (API team) and `pipeline/batch.py` (ML team)
- `contracts/schema.py` — agreed input/output field names
