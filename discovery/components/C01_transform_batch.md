## C01 — transform_batch
ID: M-001
Layer: pipeline
Source file: renuity_ml_features/pipeline/batch.py

---

**Module** — transform_batch
**ID** — M-001
**Layer** — pipeline
**Primary Responsibility** — Receives a pandas DataFrame of raw lead records with snake_case columns and returns the same DataFrame with 29 engineered feature columns appended; the single canonical implementation shared by both the ML pipeline and the Global Model API consumers.

---

**Inputs**

`df` — `pd.DataFrame` with snake_case column names. All columns are optional; missing columns are handled by the internal `_col()` helper which returns a null Series of the correct length. The following columns are consumed when present:

| Column | Type | Feature Group |
|---|---|---|
| `zip` | str (5-digit or ZIP+4) | geo, match, credit |
| `zip_codescom_lookup_latitude` | float | geo (ZIP centroid) |
| `zip_codescom_lookup_longitude` | float | geo (ZIP centroid) |
| `trustedform_latitude` | float | geo (haversine distance) |
| `trustedform_longitude` | float | geo (haversine distance) |
| `trustedform_time_zone` | str (IANA) | timezone |
| `trustedform_user_agent` | str | user-agent (12 columns) |
| `trustedform_page_url` | str (URL) | domain |
| `submission_timestamp` | str (multi-format; see note) | datetime |
| `state` | str (2-letter US code) | datetime (TZ fallback) |
| `azure_credit_filter_v_20_debug` | str | credit, zip_match |
| `azure_credit_filter_v_20_trestle_city` | str | match |
| `azure_credit_filter_v_20_trestle_email` | str | match |
| `azure_credit_filter_v_20_trestle_first_name` | str | match |
| `azure_credit_filter_v_20_trestle_link_to_phone_start_date` | str (JS-style GMT date) | phone link age |
| `lp_city` | str | match |
| `email` | str | match |
| `first_name` | str | match |
| `comments` | str | comment features |
| `google_ad_group_id` | float or str | Google ID cleanup |
| `google_adwords_id` | float or str | Google ID cleanup |
| `google_creative_id` | float or str | Google ID cleanup |
| `google_form_id` | float or str | Google ID cleanup |
| `company_name` | str | company name backfill |
| `srs_id` | str | company name backfill |
| `dispositionid` | str | RTW-22 override |
| `btd_flag` | numeric (optional) | RTW-22 override |
| `sold` | numeric (optional) | RTW-22 override |

**submission_timestamp multi-format support:** DD-MM-YYYY, YYYY-MM-DD, MM/DD/YYYY, Unix epoch (seconds or ms), ISO-8601 with or without timezone, JS `GMT+0000` format. Date-only formats produce `submission_local_hour = -1`.

**No schema validation at entry.** Extra columns are passed through unchanged. Missing columns silently produce NaN outputs for the affected features.

---

**Outputs**

Returns the input DataFrame (copied; original is not mutated) with the following 29 feature columns appended:

**Datetime features**
| Column | Type | Values / Notes |
|---|---|---|
| `submission_local_hour` | Int64 | 0–23; -1 if date-only input; NaN if unparseable or null |
| `day_of_week` | float | 0=Monday … 6=Sunday; NaN if unparseable or null |

**Match features**
| Column | Type | Values / Notes |
|---|---|---|
| `zip_match` | float | 1.0 / 0.0 / NaN (NaN if either side null) |
| `city_match` | float | 1.0 / 0.0 / NaN |
| `email_match` | float | 1.0 / 0.0 / NaN |
| `first_name_match` | float | 1.0 / 0.0 / NaN; case-insensitive, strip-normalised |

**Phone / temporal**
| Column | Type | Values / Notes |
|---|---|---|
| `months_since_phone_linked` | float | ≥ 0.0; NaN if either timestamp null or negative diff clamped to NaN; rounded to 2dp |

**Geo features**
| Column | Type | Values / Notes |
|---|---|---|
| `distance_from_zip_centroid_km` | float | Haversine km; NaN if any coordinate null; rounded to 4dp |
| `zip_timezone` | str | IANA timezone string from TimezoneFinder (IP-002) for ZIP centroid; None if coordinates null or TF returns None |

**Domain feature**
| Column | Type | Values / Notes |
|---|---|---|
| `page_root_domain` | str | Registered domain extracted from trustedform_page_url; None if null/empty/unresolvable |

**Timezone features**
| Column | Type | Values / Notes |
|---|---|---|
| `timezone_match` | float | 1.0 if trustedform TZ == zip_timezone and both in US_TIMEZONES; 0.0 if non-US TZ or mismatch; NaN if either TZ null |
| `is_non_us_timezone` | Int8 / float | 1 if TZ not in US_TIMEZONES; 0 if in US_TIMEZONES; NaN if TZ null |

**User-agent features (12 columns)**
| Column | Type | Enumerated values |
|---|---|---|
| `device_type` | str / None | `"phone"`, `"tablet"`, `"desktop"` (default), `None` (null UA) |
| `os_name` | str / None | `"iOS"`, `"iPadOS"`, `"Android"`, `"Windows"`, `"macOS"`, `"ChromeOS"`, `"Linux"`, `"Unknown"` (default), `None` (null UA) |
| `os_version` | str / None | Extracted version string (e.g. `"17.4"`, `"13"`, `"10.0"`); NaN if not parseable; None if null UA |
| `device_model` | str / None | FBDV string (e.g. `"iPhone15,2"`), Samsung model (e.g. `"SM-S918B"`), `"iPhone"`, iPad model string, `"iPad"`; NaN if not parseable; not set for non-mobile |
| `app_source` | str / None | `"Facebook"`, `"Instagram"`, `"TikTok"`, `"Snapchat"`, `"Android WebView"`, `"None"` (string literal — default for non-app browsers), `None` (null UA) |
| `is_in_app_browser` | Int8 / NA | 1 / 0 / NA (NA if null UA) |
| `is_facebook` | Int8 / NA | 1 / 0 / NA |
| `is_instagram` | Int8 / NA | 1 / 0 / NA |
| `is_webview` | Int8 / NA | 1 / 0 / NA |
| `browser_name` | str / None | `"Chrome"`, `"Safari"`, `"Firefox"`, `"Edge"`, `"Opera"`, `"Samsung Browser"`, `"UCBrowser"`, `"Facebook"`, `"Instagram"`, `"TikTok"`, `"Snapchat"`, `"Unknown"` (default), `None` (null UA) |
| `browser_version` | str / None | Extracted version string; NaN if not parseable; None if null UA |
| `browser_language` | str / None | BCP-47 style tag with underscore separator (e.g. `"en_US"`); extracted from FBLC (FB), semicolon-delimited pattern (IG), underscore pattern, or hyphen pattern (normalised); None/NaN if not detectable or null UA |

**Note on `app_source` default:** The string `"None"` (not Python `None`) is written when the UA is non-null but no social/in-app signal is detected. Python `None` is only written when the input UA was null.

**Comment features**
| Column | Type | Values / Notes |
|---|---|---|
| `commentlength` | int | Character count of stripped comment text; 0 for empty or null |
| `commentpresent` | int | 1 if non-empty and not equal to NO_COMMENT_TEXT sentinel; 0 otherwise |

**Credit features**
| Column | Type | Values / Notes |
|---|---|---|
| `experian_creditscore` | Int64 | Score extracted from debug string; NaN if absent |
| `versium_creditscore` | Int64 | Score extracted from debug string; NaN if absent |
| `versium_creditrating` | str | `"A"`, `"B"`, `"C"`, `"D"` extracted and uppercased; NaN if absent |

**Side effects**
- `btd_flag` set to 1 for rows where `dispositionid == "RTW-22"` (if `btd_flag` or `sold` columns present in input)
- `company_name` backfilled from first 3 chars of `srs_id` where company_name is null
- `google_*` columns mutated in-place: float→int→str conversion, template strings (e.g. `{adgroupid}`) passed through as-is

**Not in output:** The 29 feature columns listed above are appended; all original input columns are also present in the returned DataFrame unchanged (except `google_*`, `company_name`, `btd_flag`, `sold` which are mutated in-place as side effects).

---

**Public Interface**

```python
def transform_batch(df: pd.DataFrame) -> pd.DataFrame
```

---

**Error Behaviour**

| Call site | Error handling | Caller experience on failure |
|---|---|---|
| `pgeocode.Nominatim("us")` — batch.py:71 | None — no try/except | Exception propagates uncaught; entire transform_batch call aborts |
| `nomi.query_postal_code(...)` — batch.py:72 | None | Same as above |
| `_get_timezone_finder()` / `TimezoneFinder()` — batch.py:36–37 | None | Exception propagates uncaught; entire transform_batch call aborts |
| `tf_finder.timezone_at(...)` — batch.py:299 | None | Exception propagates uncaught |
| `tldextract.extract(...)` — batch.py:390 | try/except Exception → returns None | Per-row failure silently produces None for page_root_domain; no abort |
| Malformed DataFrame column types | Implicit — pandas coercion or NaN propagation | Most type errors produce NaN; certain incompatible types may raise pandas TypeError |
| `pd.to_datetime(...)` calls | `errors="coerce"` — unrecognised timestamps produce NaT | Silently NaT → downstream features NaN |

---

**Known Fragility**

1. **pgeocode in the hot path — no error handling.** Every call where ZIP lat/lon is missing triggers `pgeocode.Nominatim("us")` instantiation inline (not lazily cached at module level). In a cold container on the API serving path, the first request with a missing ZIP coordinate may block on a network download with no timeout, retry, or fallback.
2. **TimezoneFinder exception propagates.** If the timezone database file is corrupted or missing after installation, all calls to transform_batch will raise. No fallback to STATE_TZ.
3. **app_source default is the string `"None"`, not Python None.** A consumer checking `if not result["app_source"]` will get `False` for a non-app browser — the string `"None"` is truthy. This is a naming collision risk.
4. **`_col()` silent null promotion.** If a required column is misspelled or absent, features silently become all-NaN. There is no warning log, no schema check, and no assertion. A typo in an upstream column rename can silently degrade the entire feature group with no observable error.
5. **versium_creditrating regex captures lowercase.** Pattern `-ver([A-Da-d])` then `.str.upper()` normalises case — but the raw extracted value could be lowercase `a`–`d`. Downstream consumers that read the raw Series before `.str.upper()` is applied would see mixed case. (The `.str.upper()` is applied inline, so this is only a risk if someone copies the extraction pattern without the normalisation step.)
6. **RTW-22 override logic is duplicated.** The `btd_flag` RTW-22 block appears twice in batch.py (lines 422–431 and lines 439–443). The second block at lines 439–443 unconditionally checks `dispositionid` again and sets `btd_flag = 1` without the `"sold"` override. The first block (guarded by `if "dispositionid" in df.columns`) also sets `sold`. The duplication means the logic runs twice per call and the `print()` side-effect in the first block fires on every matching row.
7. **`months_since_phone_linked` uses 30.44 days/month.** Calendar-month calculation is approximated. Results will drift for leads whose phone was linked around month boundaries.

---

**Change Impact**

- Any column added to or removed from the 29-column output set affects both consumers (ML pipeline training and Global Model API serving path).
- Changing the value enumeration for `device_type`, `os_name`, `app_source`, or `browser_name` affects downstream model features and API consumers without any compilation error — these are string literals with no type enforcement.
- Changing `app_source` default from `"None"` (string) to `None` (Python None) would be a silent breaking change for consumers doing truthy checks.
- Adding a new input column dependency without documenting it here creates invisible coupling — the feature silently produces NaN for consumers who don't supply the new column.

---

**Callers** — NOT DETERMINABLE FROM SOURCE (external consumers: ML pipeline, Global Model API — not in this repo). Within this package: M-003 re-exports this function but does not call it.
**Calls** — M-004 (constants: RE_EXP_SCORE, RE_VER_SCORE, RE_DEBUG_ZIP, STATE_TZ, US_TIMEZONES, NO_COMMENT_TEXT)
**Integration Points Used** — IP-001 (pgeocode), IP-002 (timezonefinder), IP-003 (tldextract)
