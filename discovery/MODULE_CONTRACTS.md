# MODULE_CONTRACTS.md — renuity-ml-features
Produced by: BCE Stage 2 Sessions B and C (CC)
Date: 2026-05-05
Version: 1.0.6

Pre-session engineer annotations incorporated (2026-05-05):
- M-003 record_to_dict: output scope is uncontrolled — returns all DataFrame columns, not only 29 feature columns. Documented as open risk.
- M-001 transform_batch: device_type, os_name, app_source, browser_name value enumerations listed explicitly from source.

Component files:
- discovery/components/B01_record_to_dict.md (M-003, serving)
- discovery/components/C01_transform_batch.md (M-001, pipeline)
- discovery/components/C02_preprocess_raw_dataset.md (M-002, pipeline)
- discovery/components/C03_constants.md (M-004, infra)

---

## Module Index

| ID | Module | Layer | Source File | Component File |
|---|---|---|---|---|
| M-001 | transform_batch | pipeline | renuity_ml_features/pipeline/batch.py | C01_transform_batch.md |
| M-002 | preprocess_raw_dataset | pipeline | renuity_ml_features/pipeline/batch.py | C02_preprocess_raw_dataset.md |
| M-003 | record_to_dict | serving | renuity_ml_features/pipeline/__init__.py | B01_record_to_dict.md |
| M-004 | constants | infra | renuity_ml_features/constants.py | C03_constants.md |

---

## M-001 — transform_batch

**ID** — M-001
**Layer** — pipeline
**Source file** — renuity_ml_features/pipeline/batch.py
**Primary Responsibility** — Receives a pandas DataFrame of raw lead records with snake_case columns and returns the same DataFrame with 29 engineered feature columns appended; the single canonical implementation shared by both the ML pipeline and the Global Model API consumers.

**Inputs**

`df` — `pd.DataFrame` with snake_case column names. All columns optional; missing columns handled by `_col()` returning a null Series. Full input column table in C01_transform_batch.md.

Key consumed columns: `zip`, `zip_codescom_lookup_latitude/longitude`, `trustedform_latitude/longitude`, `trustedform_time_zone`, `trustedform_user_agent`, `trustedform_page_url`, `submission_timestamp`, `state`, `azure_credit_filter_v_20_debug`, `azure_credit_filter_v_20_trestle_*`, `lp_city`, `email`, `first_name`, `comments`, `google_*`, `company_name`, `srs_id`, `dispositionid`.

No schema validation at entry. Extra columns pass through unchanged. Missing columns silently produce NaN for affected features.

**Outputs**

Returns input DataFrame (copy; original not mutated) with 29 feature columns appended. Inline-defined value enumerations for categorical output columns:

`device_type`: `"phone"` | `"tablet"` | `"desktop"` (default for non-null UA) | `None` (null UA)

`os_name`: `"iOS"` | `"iPadOS"` | `"Android"` | `"Windows"` | `"macOS"` | `"ChromeOS"` | `"Linux"` | `"Unknown"` (default for non-null UA) | `None` (null UA)

`app_source`: `"Facebook"` | `"Instagram"` | `"TikTok"` | `"Snapchat"` | `"Android WebView"` | `"None"` (string literal — default for non-app non-null UA) | `None` (null UA)
— Note: default for a non-app browser is the string `"None"`, not Python None.

`browser_name`: `"Chrome"` | `"Safari"` | `"Firefox"` | `"Edge"` | `"Opera"` | `"Samsung Browser"` | `"UCBrowser"` | `"Facebook"` | `"Instagram"` | `"TikTok"` | `"Snapchat"` | `"Unknown"` (default for non-null UA) | `None` (null UA)

`versium_creditrating`: `"A"` | `"B"` | `"C"` | `"D"` | NaN (not matched)

Full 29-column output table with types and ranges in C01_transform_batch.md.

Side effects: `btd_flag` and `sold` set to 1 for RTW-22 disposition rows; `company_name` backfilled from `srs_id`; `google_*` columns mutated in-place.

**Public Interface**

```python
def transform_batch(df: pd.DataFrame) -> pd.DataFrame
```

**Error Behaviour**

pgeocode and TimezoneFinder calls have no try/except — exceptions propagate uncaught through transform_batch. tldextract is the sole exception-safe external call (try/except per row → None). Malformed column types produce NaN via pandas coercion in most cases. Full error behaviour table in C01_transform_batch.md.

**Known Fragility**

1. pgeocode in hot path — no error handling, no lazy module-level caching; cold-container latency unbounded on first request with missing ZIP coordinates.
2. TimezoneFinder exception propagates; no STATE_TZ fallback if TF initialization fails.
3. `app_source` default is string `"None"` (truthy), not Python `None`.
4. `_col()` silent null promotion — missing or misspelled input columns silently produce all-NaN features.
5. RTW-22 override logic duplicated at two locations in batch.py (lines 422–431 and 439–443); print() side-effect fires on matching rows.
6. `versium_creditrating` valid values not declared as a constant; pattern is inline only.

**Change Impact**

Changes to any of the 29 output columns affect both consumers. Enumerated string values for UA-derived columns have no type enforcement — silent breaking changes possible. See C01_transform_batch.md for full impact analysis.

**Callers** — NOT DETERMINABLE FROM SOURCE (ML pipeline, Global Model API — external)
**Calls** — M-004
**Integration Points Used** — IP-001, IP-002, IP-003

---

## M-002 — preprocess_raw_dataset

**ID** — M-002
**Layer** — pipeline
**Source file** — renuity_ml_features/pipeline/batch.py
**Primary Responsibility** — Normalises raw dataset column types for ML model training: boolean columns → 0/1 int, numeric columns → Int64/float, categorical columns → pandas StringDtype. ML pipeline only; not used by the API serving path.

**Inputs**

`df` — `pd.DataFrame`. Target columns are optional; absent columns silently skipped.

Boolean cols (→ 0/1 int): `trestlephoneintelligenceisprepaid`, `trestlephoneintelligenceisvalid`, `btd_flag`, `appointment_set`, `lead_issued`, `sold`

Numeric cols (→ Int64 then float): `experian_creditscore`, `versium_creditscore`, `commentlength`, `trestlephoneintelligenceactivityscore`

Categorical cols (→ StringDtype): `commentpresent`, `division`, `ap_productname`, `district`, `srs_id`, `trestlephoneintelligencecarrier`, `trestlephoneintelligencecountrycode`, `trestlephoneintelligencecountryname`, `trestlephoneintelligencelinetype`, `trestlephoneintelligenceoutcome`

**Outputs**

Returns input DataFrame (copy) with type coercions applied. No columns added or dropped.

**Public Interface**

```python
def preprocess_raw_dataset(df: pd.DataFrame) -> pd.DataFrame
```

**Error Behaviour**

Boolean coercion and StringDtype cast can raise on incompatible column types — not caught. Numeric coercion uses `errors="coerce"` — non-numeric values silently become NaN.

**Known Fragility**

1. Column lists are hardcoded — new columns require direct edits.
2. Boolean coercion maps both null and zero to 0 — null-as-unknown is not representable.
3. Double numeric coercion (Int64 then pd.to_numeric) may downcast to float64 on columns with NaNs.
4. `commentpresent` is cast to StringDtype despite being a 0/1 int from transform_batch.

**Change Impact**

Changes to column lists silently alter ML training feature sets. Logic is ML-training-specific and irrelevant to the API path.

**Callers** — NOT DETERMINABLE FROM SOURCE (ML pipeline — external)
**Calls** — None
**Integration Points Used** — None

---

## M-003 — record_to_dict

**ID** — M-003
**Layer** — serving
**Source file** — renuity_ml_features/pipeline/__init__.py
**Primary Responsibility** — Converts a single pandas Series row (transform_batch output `.iloc[0]`) to a JSON-safe dict by replacing float NaN and pd.NA with None.

**Inputs**

`row` — pandas Series; expected to be `out.iloc[0]` from transform_batch. No type or column-presence validation.

**Outputs**

Returns `dict` — all keys from `row.to_dict()` with NaN/NA → None.

**OPEN RISK — engineer-declared (2026-05-05):** Output scope is uncontrolled. The returned dict contains every column in the input Series — all original input columns plus the 29 feature columns. There is no column selection, allow-list, or projection step. API response shape is governed by whatever columns the caller's DataFrame contained, not by this package. Silent scope expansion occurs if upstream adds columns. This is not intended contract behaviour and should be addressed with explicit output column selection.

**Public Interface**

```python
def record_to_dict(row) -> dict
```

**Error Behaviour**

`row.to_dict()` raises `AttributeError` if row is not Series-like — not caught. `pd.isna()` wrapped in try/except for non-scalar cell values. No other error handling.

**Known Fragility**

1. No output column selection — all input columns pass through silently.
2. Passing a DataFrame instead of `.iloc[0]` produces an integer-keyed dict without raising.
3. Pandas imported inside the for-loop body (minor inefficiency, not a correctness risk).

**Change Impact**

Any output key-set change (from upstream column additions) alters the API consumer's JSON response without any code change in this package or observable error.

**Callers** — NOT DETERMINABLE FROM SOURCE (Global Model API — external)
**Calls** — None at runtime
**Integration Points Used** — None

---

## M-004 — constants

**ID** — M-004
**Layer** — infra
**Source file** — renuity_ml_features/constants.py
**Primary Responsibility** — Provides all shared constants for the pipeline layer: compiled regex patterns, state-to-timezone lookup (51 entries), US timezone set, and boilerplate comment sentinel. No callable behaviour.

**Inputs** — None (module-level data only)

**Outputs**

| Symbol | Type | Notes |
|---|---|---|
| `RE_EXP_SCORE` | `re.Pattern` | `-exp:(\d+)` — Experian score extraction |
| `RE_VER_SCORE` | `re.Pattern` | `-ver(\d+)` — Versium numeric score extraction |
| `RE_DEBUG_ZIP` | `re.Pattern` | `zp:(\S+)` — ZIP extraction from debug string (handles ZIP+4) |
| `NO_COMMENT_TEXT` | `str` | Boilerplate sentinel (two-space literal); see Known Fragility |
| `STATE_TZ` | `dict[str, str]` | 51-entry state → IANA timezone (single representative TZ per state) |
| `US_TIMEZONES` | `set[str]` | 9 distinct IANA strings derived from STATE_TZ at import time |

**Public Interface** — No functions; symbols imported directly.

**Error Behaviour** — Regex compilation at import time; errors are STARTUP-FATAL.

**Known Fragility**

1. `NO_COMMENT_TEXT` contains two spaces between sentences — whitespace normalisation upstream would silently break the sentinel match.
2. Multi-TZ states (TX, FL) mapped to a single representative timezone; STATE_TZ is ZIP-centroid fallback only, not primary TZ source.
3. `versium_creditrating` valid values (`A`–`D`) not declared here — inline only in transform_batch.

**Change Impact**

Regex changes affect credit extraction and ZIP matching for all callers. `NO_COMMENT_TEXT` change without data migration silently misclassifies historical records. `STATE_TZ` changes affect hour-of-day and timezone features for records without ZIP centroid coordinates.

**Callers** — M-001
**Calls** — None
**Integration Points Used** — None

---

## Completeness Status

| Section | Status | Notes |
|---|---|---|
| Session B — Serving layer (M-003) | COMPLETE | B01_record_to_dict.md |
| Session C — Pipeline layer (M-001, M-002) | COMPLETE | C01_transform_batch.md, C02_preprocess_raw_dataset.md |
| Session C — Infra layer (M-004) | COMPLETE | C03_constants.md |
| Stage 1 skeletons | N/A — none existed | All contracts produced from source directly |
| Stage 2 divergences | None — no Stage 1 baseline to diverge from | |
