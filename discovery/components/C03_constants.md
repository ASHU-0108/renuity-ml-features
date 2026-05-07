## C03 — constants
ID: M-004
Layer: infra
Source file: renuity_ml_features/constants.py

---

**Module** — constants
**ID** — M-004
**Layer** — infra
**Primary Responsibility** — Provides all shared constants for the pipeline layer: compiled regex patterns for credit score extraction, a state-to-timezone lookup table for all 50 US states and DC, a derived US timezone set, and a boilerplate comment sentinel string. No callable behaviour — all symbols are module-level data.

---

**Inputs**

None. All symbols are defined at module level and computed at import time (regex compilation). No function arguments.

---

**Outputs**

The following symbols are exported and consumed by M-001 (`transform_batch`):

| Symbol | Type | Purpose |
|---|---|---|
| `RE_EXP_SCORE` | `re.Pattern` | Matches `-exp:(\d+)` in the debug string; captures Experian credit score |
| `RE_VER_SCORE` | `re.Pattern` | Matches `-ver(\d+)` in the debug string; captures Versium numeric credit score |
| `RE_DEBUG_ZIP` | `re.Pattern` | Matches `zp:(\S+)` in the debug string; captures ZIP (handles ZIP+4 format like `07001-1234`) |
| `NO_COMMENT_TEXT` | `str` | Sentinel: `"Customer did not provide additional comments.  Please contact the customer to discuss the details of this project."` — comment text that counts as absent (two spaces between sentences) |
| `STATE_TZ` | `dict[str, str]` | Maps 2-letter US state code (uppercase) → canonical IANA `America/*` timezone string; covers all 50 states + DC (51 entries) |
| `US_TIMEZONES` | `set[str]` | `set(STATE_TZ.values())` — the 9 distinct IANA timezone strings that represent US locations; used for `is_non_us_timezone` check |

**US_TIMEZONES membership** (9 values derived from STATE_TZ):
`America/Anchorage`, `America/Chicago`, `America/Denver`, `America/Detroit`, `America/Indiana/Indianapolis`, `America/Los_Angeles`, `America/New_York`, `America/Phoenix`, `Pacific/Honolulu`

---

**Public Interface**

No functions. All symbols imported directly:
```python
from ..constants import NO_COMMENT_TEXT, RE_DEBUG_ZIP, RE_EXP_SCORE, RE_VER_SCORE, STATE_TZ, US_TIMEZONES
```

---

**Error Behaviour**

- All regex patterns are compiled at import time with `re.compile()`. A malformed pattern would raise `re.error` at import, which is STARTUP-FATAL — the package cannot be used.
- `NO_COMMENT_TEXT` is a string literal; no failure mode.
- `STATE_TZ` and `US_TIMEZONES` are dict/set literals; no failure mode.

---

**Known Fragility**

1. **`NO_COMMENT_TEXT` contains two spaces between sentences.** The sentinel string has two spaces (`".  Please"`) rather than one. A change to normalise whitespace in the comments field upstream — or in the comparison logic in `transform_batch` — would break the sentinel match. The two-space literal is the contract; it is not normalised before comparison.
2. **STATE_TZ uses single-representative timezone per state.** Multi-timezone states (TX: Central; most of TX, but El Paso is Mountain; FL: Eastern; Panhandle is Central) are mapped to a single IANA string. This is an acknowledged approximation: the `zip_timezone` from IP-002 (TimezoneFinder) is the primary source; `STATE_TZ` is only the fallback when ZIP coordinates are absent.
3. **US_TIMEZONES is derived from STATE_TZ at import time.** Adding a territory (e.g. Puerto Rico: `America/Puerto_Rico`) to STATE_TZ would automatically expand US_TIMEZONES. Removing a state's entry from STATE_TZ would shrink US_TIMEZONES and could cause leads from that state to be flagged as non-US timezone.
4. **No versium_creditrating enumeration defined here.** The letter-grade values (`A`–`D`) are extracted and uppercased inline in `transform_batch` (`-ver([A-Da-d])\b`). They are not declared as a constant in this module, making the valid range implicit and unvalidated.

---

**Change Impact**

- Any change to a regex pattern here changes credit score extraction and ZIP matching for all calls to transform_batch in both consumers.
- Changing `NO_COMMENT_TEXT` without a simultaneous data migration would cause historical records with the old sentinel text to incorrectly register as having a comment.
- Changing `STATE_TZ` affects `submission_local_hour`, `day_of_week`, and the `zip_timezone` fallback for records without ZIP centroid coordinates.

---

**Callers** — M-001 (transform_batch imports all 6 symbols)
**Calls** — None
**Integration Points Used** — None
