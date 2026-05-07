# INTEGRATION_CONTRACTS.md — renuity-ml-features
Produced by: BCE Stage 2 Session E (CC)
Date: 2026-05-06
Version: 1.0.6

No Stage 1 draft existed. All contracts produced from direct source code inspection and
reconciliation of discovery/TOPOLOGY.md A03, discovery/MODULE_CONTRACTS.md, and
discovery/INVARIANT_CATALOGUE.md.

---

## IP-001 — pgeocode / US Postal Dataset

**ID:** IP-001

**Called by:** M-001

**What the application promises to send:**

A list of 5-digit ZIP code strings. Strings are normalised by `_norm_zip()` before use but
the raw `zip` column values drive lookup eligibility. ZIPs are passed only for rows that
meet all three conditions: (1) `zip` column is present and non-null, (2) the normalised ZIP
is not `"00000"`, and (3) the row lacks pre-supplied `zip_codescom_lookup_latitude` /
`zip_codescom_lookup_longitude` values. Passed as a Python list via
`nomi.query_postal_code(missing_zips.tolist())`.

**What the application assumes it will receive:**

A pandas DataFrame with at least `latitude` and `longitude` columns, indexed by the queried
ZIP strings. Missing or unrecognised ZIPs are expected to produce NaN rows — the downstream
geo feature group tolerates NaN without raising. No other fields from the pgeocode response
are consumed.

**Auth mechanism:**

None — local dataset access. pgeocode downloads the GeoNames postal CSV to disk on first
instantiation (default cache: `~/.cache/pgeocode/` or OS-equivalent). Subsequent calls read
from disk cache. No credential, API key, or token is involved.

**Error handling assumptions:**

None. No `try/except` wraps the `pgeocode.Nominatim("us")` instantiation or the
`nomi.query_postal_code()` call in batch.py. The application assumes the call succeeds.
A network failure during initial dataset download, a corrupted local cache, or a pgeocode
internal exception would propagate uncaught through M-001 and surface to the consumer as
an unhandled exception.

**Known divergences:**

None identified. The application's stated promise (list of ZIP strings) aligns with
pgeocode's documented input contract. The assumed response format (DataFrame with
`latitude`/`longitude`) matches pgeocode's documented output.

**Gaps:**

1. No exception handling — any pgeocode failure aborts the entire `transform_batch` call
   for the affected batch or single-record request. Affects all rows, not only those with
   missing ZIP coordinates.
2. `pgeocode.Nominatim("us")` is instantiated inline at batch.py:71 on every call that
   has rows requiring lookup — it is not cached as a module-level singleton (unlike
   `TimezoneFinder`). If pgeocode does not cache the instance object internally, this
   incurs dataset re-initialisation overhead on every qualifying `transform_batch` call.
3. Network access is not controlled or observable from within this package — whether the
   deployment environment pre-caches the GeoNames dataset or has outbound network access
   is NOT DETERMINABLE FROM SOURCE.
4. No mechanism to disable or bypass the pgeocode lookup (e.g. a flag to force all-NaN
   geo output) for environments where network access is prohibited.

---

## IP-002 — timezonefinder / Timezone Database

**ID:** IP-002

**Called by:** M-001

**What the application promises to send:**

A `(lat: float, lng: float)` coordinate pair per unique coordinate present in the batch,
passed as keyword arguments to `tf_finder.timezone_at(lat=lat, lng=lng)`. Coordinates
originate from the ZIP centroid enrichment step (from pgeocode or pre-supplied
`zip_codescom_lookup_latitude` / `zip_codescom_lookup_longitude` values). Only rows with
valid (non-NaN) coordinates reach the TimezoneFinder call.

**What the application assumes it will receive:**

An IANA timezone string (e.g. `"America/Chicago"`) if the coordinates fall within a known
timezone polygon, or `None` if the coordinates are outside all known boundaries. The
application handles `None` — rows with `None` timezone fall back to the `STATE_TZ` dict
lookup using the `state` column. The application does not consume any other field from
the TimezoneFinder response.

**Auth mechanism:**

None — reads local timezone boundary files bundled with the `timezonefinder` package at
install time. No network access at runtime.

**Error handling assumptions:**

None. No `try/except` wraps `_get_timezone_finder()` or `tf_finder.timezone_at()` in
batch.py. The application assumes `TimezoneFinder()` initialises without error and that
`timezone_at()` returns a string or `None`. An exception from either call propagates
uncaught through M-001.

**Known divergences:**

None identified. The assumed response format (string or `None`) matches timezonefinder's
documented contract. The `None`-return case is handled by the STATE_TZ fallback.

**Gaps:**

1. No exception handling around `TimezoneFinder()` instantiation — a corrupted or missing
   timezone database file would raise and abort the entire `transform_batch` call.
2. The STATE_TZ fallback (via `state` column) is implemented for the case where
   `timezone_at()` returns `None` (coordinates outside known boundaries), but NOT for the
   case where `TimezoneFinder()` itself raises. If TF initialisation fails, `_get_timezone_finder()`
   raises before `timezone_at()` is ever called, and the STATE_TZ path is never reached.
   Threatened invariants: IC-3 (all 29 output columns present), IC-14 (singleton behaviour
   implicitly depends on successful init).

---

## IP-003 — tldextract / Public Suffix List

**ID:** IP-003

**Called by:** M-001

**What the application promises to send:**

A URL string — each value from the `trustedform_page_url` column, passed as
`tldextract.extract(str(url).strip())`. The string is stripped of leading/trailing
whitespace. No further normalisation is applied before the call.

**What the application assumes it will receive:**

An `ExtractResult` namedtuple. The application accesses one of two fields in order of
availability: `top_domain_under_public_suffix` (preferred) or `registered_domain` (fallback).
If the result field value is a non-empty string, it is used as `page_root_domain`. Empty
string or `None` results produce `None` for the row.

**Auth mechanism:**

None — uses a locally cached Public Suffix List (PSL) file maintained by tldextract. The
PSL may be updated by tldextract on first use or on a timed refresh schedule, depending on
tldextract configuration and whether the environment permits outbound network access.

**Error handling assumptions:**

Explicit exception handling is present — the tldextract call is wrapped in a per-row
`try/except` at batch.py:389–394. Any exception from `tldextract.extract()` returns `None`
for that row without aborting the batch. This is the only external I/O call in the package
with explicit per-row exception handling.

**Known divergences:**

None identified between the promise and the assumed response. The `ExtractResult` fields
consumed are stable across tldextract versions.

**Gaps:**

1. PSL update behaviour in production containers is NOT DETERMINABLE FROM SOURCE. If
   tldextract is permitted to update its PSL and the container has outbound network access,
   the PSL fetch happens transparently during `transform_batch` without latency budget
   or error handling. If the environment blocks outbound access, tldextract falls back to
   a bundled PSL that may be stale.
2. A stale PSL could misclassify newer TLDs or public suffixes — `page_root_domain` would
   be incorrect for affected URLs, silently degrading domain-based features without error.
