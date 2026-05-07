# TOPOLOGY.md — renuity-ml-features
Produced by: BCE Stage 2 Session A (CC)
Date: 2026-05-05
Version: 1.0.6
Path: A — Custodian-Led Extraction

A01 (Layer Boundary Map) and A03 (External System Boundary Map) produced from direct source code inspection — no Stage 1 draft existed. A02 produced in the same session; see discovery/components/A02_module_call_map.md.

---

## A01 — Layer Boundary Map

### Layer: Serving

**Description:** Public API surface exposed to consumers. Contains the re-export declarations that define the package's public contract and the `record_to_dict` serialiser used by the API team consumer path.

**Modules:**
- M-003 — `record_to_dict` (`renuity_ml_features/pipeline/__init__.py`)

**Entry points for consumers:**
- `from renuity_ml_features.pipeline import transform_batch` — ML team entry
- `from renuity_ml_features.pipeline import transform_batch, record_to_dict` — API team entry
- `from renuity_ml_features.pipeline import preprocess_raw_dataset` — ML team pre-transform step

**Boundary contract:** This layer owns no feature logic. It is a thin re-export plus serialisation adapter. Adding a new public symbol requires a change here (`__all__`) and a corresponding implementation in the pipeline layer.

**Failure mode:** If the pipeline layer (M-001 or M-002) fails to import, this layer's own import fails. Consumer receives `ImportError` at startup. No partial availability — all three public exports come from the same import statement.

---

### Layer: Pipeline

**Description:** Core feature engineering computation. Single canonical implementation of all 29 output columns. Both the ML team and the API team call the same functions in this layer — this is the architectural invariant that eliminates train/serve skew.

**Modules:**
- M-001 — `transform_batch` (`renuity_ml_features/pipeline/batch.py`)
- M-002 — `preprocess_raw_dataset` (`renuity_ml_features/pipeline/batch.py`)

**Primary function — M-001 `transform_batch(df: pd.DataFrame) -> pd.DataFrame`:**
- Input: pandas DataFrame with snake_case columns (any subset of expected columns; missing columns handled via `_col()` helper returning a null Series)
- Output: input DataFrame with 29 feature columns appended
- Side effects: `pgeocode.Nominatim("us")` instantiated inline at batch.py:71 on every transform_batch call where rows require ZIP centroid enrichment — no module-level singleton (contrast with IP-002). `TimezoneFinder` uses a lazy module-level singleton (`_TF`, batch.py:32–37) — instantiated once per process on first relevant call, then reused.
- No explicit error handling around external I/O calls; exceptions from pgeocode or TimezoneFinder propagate uncaught
- Missing input columns silently produce NaN outputs — no validation or schema enforcement at function boundary

**Secondary function — M-002 `preprocess_raw_dataset(df: pd.DataFrame) -> pd.DataFrame`:**
- Input: DataFrame (typically the output of transform_batch)
- Output: DataFrame with boolean, numeric, and categorical columns normalised for ML training
- No external I/O; pure pandas type coercion
- Column lists (bool_cols, num_cols, cat_cols) are hardcoded; columns not in the list are passed through unchanged

**Failure modes:**
- Malformed input DataFrame (wrong column names, unexpected types): silent NaN propagation for most cases; potential pandas TypeError if a column contains a type incompatible with str/numeric operations
- pgeocode raises (network unavailable, corrupted cache): exception propagates through transform_batch to consumer
- TimezoneFinder raises (corrupted database file): exception propagates through transform_batch to consumer

---

### Layer: Infra

**Description:** Shared constants — compiled regex patterns, lookup tables, sentinel values. No callable behaviour. Loaded at import time; any error here is STARTUP-FATAL.

**Modules:**
- M-004 — `constants` (`renuity_ml_features/constants.py`)

**Contents:**
- `RE_EXP_SCORE` — compiled regex for Experian credit score extraction from debug string
- `RE_VER_SCORE` — compiled regex for Versium credit score extraction from debug string
- `RE_DEBUG_ZIP` — compiled regex for ZIP extraction from debug string (handles ZIP+4 format)
- `NO_COMMENT_TEXT` — sentinel string for the boilerplate "no comment" value that counts as absent
- `STATE_TZ` — dict mapping all 50 US states + DC to canonical IANA timezone strings; used as fallback when ZIP centroid lookup fails
- `US_TIMEZONES` — set derived from STATE_TZ values; used for `is_non_us_timezone` flag

**Failure mode:** STARTUP-FATAL. Regex compilation errors or syntax errors surface on first package import and prevent all downstream use.

---

## A02 — Module Call Map

See: `discovery/components/A02_module_call_map.md`

Module Roster summary:

| ID | Module Name | Source File | Layer |
|---|---|---|---|
| M-001 | transform_batch | renuity_ml_features/pipeline/batch.py | pipeline |
| M-002 | preprocess_raw_dataset | renuity_ml_features/pipeline/batch.py | pipeline |
| M-003 | record_to_dict | renuity_ml_features/pipeline/__init__.py | serving |
| M-004 | constants | renuity_ml_features/constants.py | infra |

Call edges summary:

| Edge | Type |
|---|---|
| M-001 --[CALLS]--> M-004 | Runtime — constants used throughout transform_batch |
| M-003 --[IMPORTS]--> M-001 | Structural re-export |
| M-003 --[IMPORTS]--> M-002 | Structural re-export |

---

## A03 — External System Boundary Map

### IP-001 — pgeocode / US Postal Dataset

**ID:** IP-001
**System:** pgeocode Python package — US postal code centroid data (GeoNames dataset)
**Purpose:** ZIP code → latitude/longitude centroid lookup; used to resolve geo features when the input row does not supply `zip_codescom_lookup_latitude` / `zip_codescom_lookup_longitude`
**Called by:** M-001 (transform_batch, batch.py:71)
**Call site:** `pgeocode.Nominatim("us")` instantiated inline; `nomi.query_postal_code(missing_zips.tolist())` called
**Auth mechanism:** None — local dataset access (GeoNames CSV cached to disk on first use via pgeocode internals)
**Network dependency:** YES — pgeocode downloads the GeoNames postal dataset on first instantiation if the local cache (`~/.cache/pgeocode/` or equivalent) is absent. Subsequent calls use the disk cache. Network access is not controlled or observable from within this package.
**Request:** List of 5-digit ZIP strings
**Response:** DataFrame with `latitude`, `longitude` columns indexed by ZIP; missing ZIPs produce NaN rows
**Error handling:** NOT DETERMINABLE FROM SOURCE — no try/except wraps the pgeocode calls in batch.py; a network failure or cache corruption would raise and propagate uncaught through transform_batch
**Retry:** None
**Fragility note (from INTAKE_SUMMARY Pain Point #3):** pgeocode sits in the hot path of transform_batch. Any call with rows that have missing ZIP lat/lon (common in production) triggers instantiation. In the API serving path (single-record calls), this means pgeocode is instantiated on a high fraction of requests. First-call latency in a cold container is unbounded.

---

### IP-002 — timezonefinder / Timezone Database

**ID:** IP-002
**System:** timezonefinder Python package — IANA timezone polygon lookup from lat/lon
**Purpose:** Resolves (latitude, longitude) coordinates to an IANA timezone string (e.g. `America/Chicago`); used to determine `zip_timezone`, which feeds `timezone_match` and `is_non_us_timezone`
**Called by:** M-001 (transform_batch, batch.py:293–301)
**Call site:** `_get_timezone_finder()` → `TimezoneFinder()` (lazy singleton, batch.py:32–37); then `tf_finder.timezone_at(lat=..., lng=...)` called per unique (lat, lon) pair
**Auth mechanism:** None — reads local bundled timezone boundary files installed with the package
**Network dependency:** NO — timezone data is bundled as package data; no runtime network access
**Request:** `(lat: float, lng: float)` coordinate pair
**Response:** IANA timezone string or `None` if coordinates fall outside known boundaries
**Error handling:** NOT DETERMINABLE FROM SOURCE — no try/except around `_get_timezone_finder()` or `timezone_at()` calls; an exception from TimezoneFinder propagates through transform_batch
**Retry:** None
**Singleton pattern:** `_TF` module-level variable in batch.py; instantiated once per Python process. On cold start, TimezoneFinder reads timezone boundary data from disk (disk I/O, tens of MB). Subsequent calls within the same process pay no instantiation cost.

---

### IP-003 — tldextract / Public Suffix List

**ID:** IP-003
**System:** tldextract Python package — URL domain extraction using the Mozilla Public Suffix List
**Purpose:** Extracts the registered domain from `trustedform_page_url`; output is the `page_root_domain` feature column
**Called by:** M-001 (transform_batch, batch.py:390–394)
**Call site:** `tldextract.extract(str(url).strip())` called per row inside a list comprehension; result field `top_domain_under_public_suffix` or `registered_domain` consumed
**Auth mechanism:** None — uses locally cached Public Suffix List
**Network dependency:** CONDITIONAL — tldextract fetches the Mozilla Public Suffix List (PSL) on first use if the local cache is stale or absent. In production containers, PSL update can be disabled via tldextract configuration; whether this is done in the deployment environment is NOT DETERMINABLE FROM SOURCE.
**Request:** URL string
**Response:** `ExtractResult` namedtuple with `subdomain`, `domain`, `suffix`, `registered_domain`, `top_domain_under_public_suffix`
**Error handling:** Explicit — wrapped in try/except at batch.py:389–394; any exception returns `None` for that row. This is the only external I/O in the package with explicit exception handling.
**Retry:** None

---

## Annotation Checklist Status

| Section | Status | Notes |
|---|---|---|
| A01 — Layer Boundary Map | COMPLETE | Produced from source; no Stage 1 draft to reconcile against |
| A02 — Module Call Map | COMPLETE | See discovery/components/A02_module_call_map.md |
| A03 — External System Boundary Map | COMPLETE | 3 external systems identified; IP-001, IP-002, IP-003 assigned |

---

## Stage 2 Completeness Summary — 2026-05-06
Produced by: BCE Stage 2 Session A0–E (CC)

| Artifact | Status | NOT DETERMINABLE count | Divergences from Stage 1 | Notes |
|---|---|---|---|---|
| TOPOLOGY.md | COMPLETE | 3 | N/A — no Stage 1 baseline existed | NDFs: IP-001 error handling, IP-002 error handling, IP-003 network dependency in production |
| MODULE_CONTRACTS.md | COMPLETE | 3 | N/A — no Stage 1 baseline existed | NDFs: callers of M-001, M-002, M-003 (all external — not determinable from source) |
| INTEGRATION_CONTRACTS.md | COMPLETE | 2 | N/A — Stage 2 only | NDFs: pgeocode pre-cache policy in deployment (IP-001), tldextract PSL refresh policy in production (IP-003) |
| INVARIANT_CATALOGUE.md | COMPLETE | 1 | N/A — no Stage 1 baseline existed | NDF: whether IC-4 btd_flag unconditional creation was intentional |
| RISK_REGISTER.md | COMPLETE | 2 | N/A — no Stage 1 baseline existed | NDFs: consumer version alignment (R-006), tldextract PSL refresh policy (R-013) |

Stage-2-Divergence items requiring engineer resolution before Stage 3:
None — no Stage 1 baseline existed for this project (Path A). All five living artifacts
were produced directly from source in Stage 2. No divergences are possible.

Human gate required before Stage 3 begins.
Engineer sign-off: Ashutosh Singh — 2026-05-06
All NOT DETERMINABLE entries reviewed and accepted as genuine observability gaps.
Zero divergences confirmed. Stage 3 approved to proceed.
