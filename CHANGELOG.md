# Changelog

## [0.2.0] - 2026-04-01

### Changed
- `constants.py`: timezone map switched to `America/*` format (matches `timezonefinder` output); removed `TZ_RULES`, credit rating/backfill constants
- `credit.py`: `azure_zip_match` → `zip_match` (int 1/0/NaN, handles ZIP+4); Trestle match outputs renamed (`azure_*` prefix removed) and now return int instead of bool; missing sides → NaN instead of False; added `versium_creditrating` output; removed `compute_credit_rating` and `backfill_credit_score`
- `datetime.py`: `compute_submission_hour` now accepts multiple timestamp formats (DD-MM-YYYY, Unix ms/s, ISO8601) — date-only timestamps → -1; `compute_months_since_linked` now returns decimal months (negative → None/NaN instead of clipping to 0)
- `geo.py`: `compute_timezone_match` now derives ZIP timezone from coordinates via `timezonefinder` (replaces state-based lookup); returns 3 outputs: `timezone_match`, `is_non_us_timezone`, `zip_timezone`; distance formula updated to `arctan2`; removed `normalize_us_timezone`
- `user_agent.py`: expanded from 5 to 12 output columns; `device_type` values lowercased (`phone` replaces `Mobile`); `os_name` uses `macOS`/`ChromeOS`; `app_source` splits Facebook and Instagram; added `os_version`, `device_model`, `is_facebook`, `is_instagram`, `is_webview`, `browser_version`, `browser_language`
- `text.py`: uses `top_domain_under_public_suffix` (with fallback) for more reliable eTLD+1 extraction
- `contracts/schema.py`: all output field names updated; input field names aligned with ML team DataFrame columns (`state`, `zip`, `lp_city`, `zip_codescom_lookup_*`)
- `pipeline/batch.py` and `pipeline/record.py`: updated to new function signatures and column names
- `setup.py`: bumped to 0.2.0; added `timezonefinder` to base deps; added `pgeocode` to `[ml]` extras

### Added
- `geo.py`: `enrich_zip_centroids` — fills missing ZIP centroid lat/lon via `pgeocode` (ML batch only)
- `transformations/google_ids.py`: `convert_google_ids` / `convert_google_id_value` — normalises Google ID float→string artefacts

## [1.0.0] - 2026-03-11

### Added
- Initial release of shared feature engineering package
- Dual-mode transformation functions (scalar + pandas Series) in `transformations/`
  - `geo.py` — Haversine distance, timezone normalization & match
  - `credit.py` — Experian/Versium score extraction, ZIP match, Trestle matches
  - `datetime.py` — Submission hour (UTC→local), months since linked
  - `user_agent.py` — Device type, OS, browser, app source parsing
  - `text.py` — Root domain extraction (eTLD+1)
  - `comments.py` — Comment length and presence
  - `questions.py` — Question field mapping
- Pipeline orchestrators
  - `pipeline/record.py` — Single dict processing (API team)
  - `pipeline/batch.py` — DataFrame processing (ML team), same functions
- `contracts/schema.py` — Agreed input/output field names
