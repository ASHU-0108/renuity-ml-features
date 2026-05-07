# INVARIANT_CATALOGUE.md — renuity-ml-features
Produced by: BCE Stage 2 Session D (CC)
Date: 2026-05-05
Version: 1.0.6

No Stage 1 draft existed. All invariants surfaced from direct source code walkthrough covering every data touchpoint in batch.py, pipeline/__init__.py, and constants.py.

Sources read:
- discovery/MODULE_CONTRACTS.md
- discovery/components/A02_module_call_map.md
- discovery/components/C01_transform_batch.md (Known Fragility section)
- renuity_ml_features/pipeline/batch.py (full)
- renuity_ml_features/pipeline/__init__.py (full)
- renuity_ml_features/constants.py (full)

---

## IC-1 — Missing input columns yield NaN feature outputs, not exceptions

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:57–59 — `_col()` helper; `pipeline/batch.py:transform_batch`
**Owning module:** M-001
**Enforcing modules:** M-001

The internal `_col(name)` helper returns `pd.Series([None] * len(df), index=df.index)` when `name` is absent from the DataFrame. Every input column access in `transform_batch` uses `_col()` rather than direct `df[name]` indexing. The result is that a row with no recognised input columns will produce a valid 29-column output with all feature values NaN — transform_batch never raises on a missing column.

**Rationale:** Both consumers pass DataFrames with varying column sets (the ML pipeline CSV schema may change over time; the API consumer wraps a dict that may omit optional fields). The package must tolerate incomplete input without aborting batch processing.

**Violation risk:** Any future code that accesses `df["column_name"]` directly (bypassing `_col()`) would break this invariant — missing columns would raise `KeyError` for the entire batch rather than silently producing NaN for affected rows.

---

## IC-2 — Output row count equals input row count

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES (implicitly — no groupby, filter, or aggregation operation in transform_batch)
**Enforcement point:** batch.py:41–445 — no reduce operation present; all logic is element-wise or vectorized over the shared index
**Owning module:** M-001
**Enforcing modules:** M-001

`transform_batch` contains no `groupby().agg()`, `drop()`, `merge()` (left join only), or row-filtering operations. Output always has the same number of rows as input.

**Rationale:** The ML pipeline processes fixed-size batches and expects the same count back. The API consumer wraps a single-record DataFrame and calls `.iloc[0]` on the result — a different row count would produce silent data errors.

**Violation risk:** Adding a `dropna()`, `drop_duplicates()`, or filtering operation inside transform_batch would silently alter the row count, corrupting batch outputs and causing `.iloc[0]` to retrieve the wrong row on the API path.

---

## IC-3 — All 29 named output feature columns are always present in the returned DataFrame

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES — all 29 columns are assigned unconditionally via `df["column"] = ...` regardless of input; they may be NaN but the column key always exists
**Enforcement point:** batch.py throughout transform_batch — each feature group writes its output column(s) unconditionally
**Owning module:** M-001
**Enforcing modules:** M-001

Output columns: `submission_local_hour`, `day_of_week`, `zip_match`, `city_match`, `email_match`, `first_name_match`, `months_since_phone_linked`, `distance_from_zip_centroid_km`, `page_root_domain`, `timezone_match`, `is_non_us_timezone`, `zip_timezone`, `device_type`, `os_name`, `os_version`, `device_model`, `app_source`, `is_in_app_browser`, `is_facebook`, `is_instagram`, `is_webview`, `browser_name`, `browser_version`, `browser_language`, `commentlength`, `commentpresent`, `experian_creditscore`, `versium_creditscore`, `versium_creditrating`.

**Rationale:** Consumers index into specific column names by string. A conditionally-absent column would raise `KeyError` in the consumer's indexing code without any warning in this package.

**Violation risk:** Wrapping a feature group's output column assignment in a conditional guard (`if "input_col" in df.columns: df["output_col"] = ...`) would break this invariant — the output column would be absent when the corresponding input column is missing, rather than NaN.

---

## IC-4 — btd_flag is always present in transform_batch output, even when absent from input

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES — batch.py:441–442 unconditionally creates `btd_flag` as NaN if absent: `if "btd_flag" not in df.columns: df["btd_flag"] = np.nan`
**Enforcement point:** batch.py:441–442 — second RTW-22 block (unguarded); `pipeline/batch.py:transform_batch`
**Owning module:** M-001
**Enforcing modules:** M-001

This invariant is an emergent consequence of the duplicated RTW-22 logic. The second block (lines 438–443) runs unconditionally via `_col("dispositionid")` rather than behind a column-presence guard. It creates `btd_flag = NaN` if the column was not in the input, then sets it to 1 for any matching RTW-22 rows. This means `btd_flag` is always in the output regardless of whether the caller's DataFrame contained it.

**btd_flag output semantics:**
- 1 — row has `dispositionid == "RTW-22"` (with str-strip normalisation applied by second block)
- NaN — all other rows (or all rows if `dispositionid` absent)

**Note on duplication:** The first RTW-22 block (lines 422–431) is guarded by `if "dispositionid" in df.columns`, uses exact string comparison (no strip), and also sets `sold = 1` and prints to stdout. The second block uses `_col()` with str-strip normalisation but does not touch `sold`. When `dispositionid` is present, both blocks run — `btd_flag` is written twice for RTW-22 rows; `sold` is only set by the first block.

**Rationale (intent inferred):** The second block appears to have been added to ensure `btd_flag` is always in the output schema, decoupled from whether the caller supplied `dispositionid`. Whether this was intentional is NOT DETERMINABLE FROM SOURCE — it may be an accidental side effect of the duplication.

**Cross-reference — IC-3:** `btd_flag` is not one of the 29 feature columns enumerated in IC-3. Its unconditional presence in the output is governed separately by the RTW-22 duplication side effect documented here.

**Violation risk:** Removing the second RTW-22 block to clean up the duplication would break this invariant — `btd_flag` would no longer be unconditionally present in output, and any consumer that assumes it is would encounter KeyError.

---

## IC-5 — months_since_phone_linked is always ≥ 0 or NaN — never negative

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:380 — `diff_months.where(diff_months >= 0, other=np.nan)`; `pipeline/batch.py:transform_batch`
**Owning module:** M-001
**Enforcing modules:** M-001

Negative month differences — where the phone was linked after the submission timestamp — are replaced with NaN. This clamp is explicit and unconditional.

**Rationale:** A negative value would imply a phone was linked in the future relative to the lead submission, which represents either data corruption or clock skew in the upstream system. The clamp prevents the ML model from receiving a nonsensical negative feature value.

**Violation risk:** Removing the `.where()` clamp would silently pass negative values to the model for leads where Trestle data arrives before the submission timestamp is finalized.

---

## IC-6 — Binary feature and flag columns are always {0, 1, NaN} or {0, 1, NA} — never intermediate values

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES — enforced by `np.where()` patterns and the `_bool_flag()` helper
**Enforcement point:** batch.py:103–107 (zip_match); batch.py:111–119 (_vmatch, city/email/first_name match); batch.py:198–206 (_bool_flag, is_* flags); batch.py:314–322 (timezone_match, is_non_us_timezone)
**Owning module:** M-001
**Enforcing modules:** M-001

Affected columns and their null type:
- `zip_match`, `city_match`, `email_match`, `first_name_match`: float — values are 0.0, 1.0, or NaN
- `is_facebook`, `is_instagram`, `is_webview`, `is_in_app_browser`: Int8 — values are 0, 1, or pd.NA
- `timezone_match`: float — values are 0.0, 1.0, or NaN
- `is_non_us_timezone`: float/Int8-like — values are 0, 1, or NaN/pd.NA
- `commentpresent`: int — values are 0 or 1 only (never NaN; see IC-7)

**Rationale:** ML models trained on these columns as binary indicators depend on them never containing partial or multi-value encodings. An intermediate value would silently shift the model's learned decision boundary.

**Violation risk:** Any change to `_vmatch`, `_bool_flag`, or the `np.where()` patterns that allows partial matches or fractional values to pass through would corrupt the feature distribution without raising an error.

---

## IC-7 — commentpresent is always 0 or 1 — never NaN

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:401–406 — `comments.fillna("").astype(str).str.strip()` ensures null comments become empty string before evaluation; `np.where(cond, 0, 1)` always returns 0 or 1
**Owning module:** M-001
**Enforcing modules:** M-001

Unlike other binary columns (IC-6) which propagate NaN when their input is null, `commentpresent` explicitly handles null input via `fillna("")`. A null `comments` value becomes an empty string, which evaluates to `commentpresent = 0`. There is no NaN path.

**Rationale:** Comment presence is always determinable — either the lead provided a comment or they did not. A null comments field means no comment was provided, which maps to `commentpresent = 0`. This is semantically distinct from "unknown" (NaN) and must never be conflated with it.

**Violation risk:** Removing the `fillna("")` would change null-comment rows from `commentpresent = 0` to `commentpresent = NaN`, silently changing the feature distribution for the most common case (no comment).

---

## IC-8 — submission_local_hour = −1 is the sentinel for date-only timestamps

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:364 — `hour[~has_time & parsed.notna()] = -1`
**Owning module:** M-001
**Enforcing modules:** M-001

When `submission_timestamp` is a date-only string (YYYY-MM-DD, MM/DD/YYYY, DD-MM-YYYY), the date parses successfully but `has_time = False`. The hour is set to −1 rather than NaN. NaN is reserved for rows where the timestamp is null or completely unparseable. The distinction is:
- NaN — no timestamp provided or timestamp could not be parsed at all
- −1 — timestamp was provided and parsed as a date but carried no time component
- 0–23 — timestamp was provided with a time component; local-timezone-converted hour

**Rationale:** A downstream model or business rule that filters on `submission_local_hour` must be able to distinguish "we don't know what time" from "the lead came in on a specific date but with no time recorded." Treating both as NaN would lose the signal that a valid date was present.

**Violation risk:** Replacing the −1 sentinel with NaN (e.g., to simplify downstream handling) would silently merge the "date-only" category with the "no timestamp" category, losing information.

---

## IC-9 — app_source default for non-null UA without a detectable app signal is the string "None", not Python None

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:190 — `app_source = pd.Series("None", index=ua_str.index, dtype=object)`; Python None only written at batch.py:196 for `was_null` rows
**Owning module:** M-001
**Enforcing modules:** M-001

Two distinct null representations are in use for `app_source`:
- Python `None` — the user agent string was absent from the input record
- String `"None"` — a user agent was present but matched no social/in-app browser signal

**Rationale:** The distinction matters for the ML model and for the API consumer. A missing UA cannot be distinguished from a non-app browser if both are Python None. String `"None"` is truthy in Python; callers must not check `if not row["app_source"]` to detect the "no app" case.

**Violation risk:** Changing the default from the string `"None"` to Python `None` would silently merge "no app browser detected" with "no UA provided," making the two cases indistinguishable downstream. Changing it to an empty string `""` would be a breaking change for consumers string-matching on "None."

---

## IC-10 — versium_creditrating is always uppercase when non-null

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:94 — `.str.extract(r"-ver([A-Da-d])\b", expand=False).str.upper()`
**Owning module:** M-001
**Enforcing modules:** M-001

The extraction regex captures both uppercase (`A`–`D`) and lowercase (`a`–`d`) letters. `.str.upper()` normalises the extracted value to uppercase before writing. The valid output set is `{"A", "B", "C", "D", NaN}`.

**Rationale:** The credit rating vocabulary is `A`/`B`/`C`/`D`. Without normalisation, mixed-case values could appear based on whether the upstream debug string uses lowercase or uppercase, producing phantom categories (`"a"`, `"b"`, etc.) in the ML model's categorical encoding.

**Violation risk:** Removing `.str.upper()` would allow lowercase letters to appear in the output, silently adding new categorical values to the feature without any schema error.

---

## IC-11 — Caller's input DataFrame is not mutated by transform_batch or preprocess_raw_dataset

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:55 — `df = df.copy()` (transform_batch); batch.py:451 — `df = df.copy()` (preprocess_raw_dataset)
**Owning module:** M-001, M-002
**Enforcing modules:** M-001, M-002

Both public pipeline functions create a copy of the input DataFrame as their first operation. All subsequent mutations (column assignments, in-place writes for `google_*`, `btd_flag`, `company_name`) operate on the copy. The caller's original DataFrame is unchanged.

**Rationale:** Consumers may reuse the original DataFrame for logging, debugging, or passing to another function. Silent mutation of the caller's object would be an invisible bug — the caller would observe unexpected column values with no error or warning.

**Violation risk:** Any refactor that moves column mutations before the `df.copy()` call, or that adds a new mutation path operating on the original `df` parameter, would break this invariant.

---

## IC-12 — transform_batch is the single canonical implementation of all 29 feature columns

**Scope:** GLOBAL (architectural)
**Source:** Code-observed + INTAKE_SUMMARY.md (system origin)
**Currently enforced:** PARTIAL — enforced by the package's existence and both consumers importing it; the package cannot prevent a consumer from forking or reimplementing feature logic outside this package
**Enforcement point:** renuity_ml_features/pipeline/batch.py — sole location of all feature logic; renuity_ml_features/pipeline/__init__.py — sole public export point
**Owning module:** M-001
**Enforcing modules:** M-001, M-003

The original problem this package solved was feature engineering drift from duplicated implementations across the ML training pipeline and the Global Model API. The architectural invariant is: no consumer maintains a separate implementation of any of the 29 feature columns.

**Rationale:** Divergence between training and serving features produces train/serve skew — a model trained on one set of feature values scores differently on identical input than intended. This package exists to make that skew structurally impossible. This is the primary invariant of this package — all others exist in service of it.

**Violation risk:** Reimplementing any feature column in a consumer repository — even as a temporary workaround — reintroduces the original problem. There is no automated check that enforces this across repositories.

---

## IC-13 — zip_match normalizes both sides to 5-digit before comparison (ZIP+4 stripped)

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:97–106 — `_norm_zip()` applied to both `ext_zip` (from debug string) and `form_zip` (from the `zip` column) before comparison
**Owning module:** M-001
**Enforcing modules:** M-001

`_norm_zip()` strips whitespace, splits on `-`, takes the first segment, zero-pads to 5 digits, and takes the first 5 characters. This handles ZIP+4 format (e.g. `"07001-1234"` → `"07001"`) on both sides of the comparison.

**Rationale:** The debug string may contain ZIP+4 from Experian/Versium data while the form field may contain only 5-digit ZIP. Without normalisation, `"07001-1234" != "07001"` — a valid geographic match would be missed.

**Violation risk:** Applying `_norm_zip()` to only one side of the comparison, or removing it from either side, would produce false negatives on ZIP+4 records.

---

## IC-14 — TimezoneFinder is instantiated at most once per Python process (lazy singleton)

**Scope:** GLOBAL (performance invariant)
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:29–37 — `_TF = None` module-level sentinel; `_get_timezone_finder()` checks `if _TF is None` before instantiating
**Owning module:** M-001
**Enforcing modules:** M-001

`TimezoneFinder()` reads tens of megabytes of timezone boundary data from disk on instantiation. The singleton pattern ensures this cost is paid once per process. On the API serving path — where transform_batch may be called hundreds of times per second — repeated instantiation would be prohibitive.

**Rationale:** API serving latency depends on this singleton being warm. A cold instantiation adds hundreds of milliseconds to the first affected request.

**Violation risk:** Any code that sets `_TF = None` after initialisation (e.g., in a test teardown), calls `TimezoneFinder()` directly bypassing `_get_timezone_finder()`, or reloads the batch module would force re-instantiation, adding unexpected latency spikes.

---

## IC-15 — ZIP code "00000" is excluded from pgeocode centroid enrichment

**Scope:** GLOBAL
**Source:** Code-observed
**Currently enforced:** YES
**Enforcement point:** batch.py:67 — `(_col("zip").astype(str).str.strip() != "00000")` — part of the `missing_mask` guard that controls pgeocode lookup
**Owning module:** M-001
**Enforcing modules:** M-001

`"00000"` is a known placeholder/null sentinel for ZIP code in upstream lead data. Including it in the pgeocode lookup would return coordinates for a non-existent or erroneous postal code, corrupting the geo feature group for affected rows.

**Rationale:** Lead records with `zip = "00000"` have no valid geography. Enriching them would produce plausible-looking but incorrect coordinates, leading to a plausible-looking but incorrect `distance_from_zip_centroid_km` and `zip_timezone` — errors that are harder to detect than NaN.

**Violation risk:** Removing the `"00000"` guard would silently enrich invalid ZIP records with pgeocode results, producing incorrect geo features that could bias model scoring for leads with missing ZIPs.

---

## Summary Table

| ID | Invariant (brief) | Enforced | Enforcement Point | Owning Module |
|---|---|---|---|---|
| IC-1 | Missing input columns → NaN, not exception | YES | batch.py:57–59 (`_col`) | M-001 |
| IC-2 | Output row count = input row count | YES | batch.py:41–445 (no reduce ops) | M-001 |
| IC-3 | All 29 output feature columns always present | YES | batch.py throughout | M-001 |
| IC-4 | btd_flag always present in output (unconditionally created) | YES | batch.py:441–442 | M-001 |
| IC-5 | months_since_phone_linked ≥ 0 or NaN | YES | batch.py:380 | M-001 |
| IC-6 | Binary flag/match columns always {0, 1, NaN/NA} | YES | batch.py:103–322 | M-001 |
| IC-7 | commentpresent always 0 or 1, never NaN | YES | batch.py:401–406 | M-001 |
| IC-8 | submission_local_hour = −1 sentinel for date-only | YES | batch.py:364 | M-001 |
| IC-9 | app_source default is string "None", not Python None | YES | batch.py:190 | M-001 |
| IC-10 | versium_creditrating always uppercase when non-null | YES | batch.py:94 | M-001 |
| IC-11 | Caller's DataFrame not mutated (copy-first) | YES | batch.py:55, 451 | M-001, M-002 |
| IC-12 | transform_batch is sole canonical feature implementation | PARTIAL | Architecture only | M-001 |
| IC-13 | zip_match normalizes both sides to 5-digit (ZIP+4 stripped) | YES | batch.py:97–106 | M-001 |
| IC-14 | TimezoneFinder singleton — instantiated once per process | YES | batch.py:29–37 | M-001 |
| IC-15 | ZIP "00000" excluded from pgeocode enrichment | YES | batch.py:67 | M-001 |
