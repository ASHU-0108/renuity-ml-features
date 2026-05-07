# RISK_REGISTER.md — renuity-ml-features
Produced by: BCE Stage 2 Session E (CC)
Date: 2026-05-06
Version: 1.0.6

No Stage 1 draft existed. All risks surfaced from reconciliation of:
- discovery/INTAKE_SUMMARY.md (Known Pain Points)
- discovery/MODULE_CONTRACTS.md (Known Fragility fields for all four modules)
- discovery/INVARIANT_CATALOGUE.md (Violation Risk fields)
- discovery/INTEGRATION_CONTRACTS.md (Gaps fields, all three integration points)
- discovery/TOPOLOGY.md A03 (Error Handling fields)

Risk severity scale:
- CRITICAL — unhandled failure aborts serving path or corrupts model output silently
- HIGH — significant operational or correctness risk; remediation required before major version change
- MEDIUM — technical debt or latent risk; should be addressed in near-term sprint
- LOW — minor fragility or documentation gap; no immediate production impact

---

## R-001 — pgeocode in hot path with no exception handling

**ID:** R-001
**Severity:** CRITICAL
**Affected modules:** M-001
**Integration point:** IP-001
**Threatened invariants:** IC-2, IC-3

pgeocode.Nominatim is instantiated and queried inline within `transform_batch` with no
`try/except`. Any failure — network unavailable during initial dataset download, corrupted
local cache, or internal pgeocode error — raises an unhandled exception that propagates
through M-001 and aborts the entire batch or single-record serving call.

Additionally, `pgeocode.Nominatim("us")` is instantiated at batch.py:71 on every
`transform_batch` call that has rows requiring ZIP centroid enrichment. Unlike
`TimezoneFinder`, pgeocode is not cached as a module-level singleton. If pgeocode does not
internally cache the Nominatim instance, each qualifying call pays dataset re-initialisation
cost.

In the API serving path, nearly every single-record call triggers a pgeocode lookup (missing
ZIP coordinates are the common case). First-call latency in a cold container is unbounded.

**Action:** Add exception handling around pgeocode instantiation and query; implement a
module-level `_NOMI` singleton pattern matching `_TF`; document pre-cache requirement for
container deployment.

---

## R-002 — TimezoneFinder exception propagates; STATE_TZ fallback not reachable on init failure

**ID:** R-002
**Severity:** HIGH
**Affected modules:** M-001
**Integration point:** IP-002
**Threatened invariants:** IC-3, IC-14

`_get_timezone_finder()` and `tf_finder.timezone_at()` have no `try/except`. A corrupted
or missing timezone boundary file causes `TimezoneFinder()` initialisation to raise,
which propagates uncaught through M-001. The STATE_TZ fallback via the `state` column is
only reached when `timezone_at()` returns `None` (coordinates outside polygon boundaries)
— it is not reached when TF initialisation itself fails. An init failure leaves `zip_timezone`,
`timezone_match`, and `is_non_us_timezone` unproduceable for the entire batch.

**Action:** Wrap `_get_timezone_finder()` in a try/except; on failure, log and fall back to
STATE_TZ path for all rows rather than raising.

---

## R-003 — record_to_dict returns all DataFrame columns — API response shape uncontrolled

**ID:** R-003
**Severity:** HIGH
**Affected modules:** M-003
**Threatened invariants:** IC-3 (indirectly — output scope exceeds the 29 feature columns)

`record_to_dict` calls `row.to_dict()` on the full input Series, returning every column
present in the caller's DataFrame — all original input columns plus the 29 feature columns.
There is no allow-list, column selection, or projection step. If the caller's upstream
pipeline adds new columns (e.g. internal audit fields, PII), they are silently included
in the API JSON response without any code change in this package or observable error.

This risk was engineer-declared on 2026-05-05.

**Action:** Add an explicit output column list (the 29 feature column names from IC-3);
project to that list before serialisation. Coordinate with Global Model API team on any
additional columns they intentionally pass through.

---

## R-004 — RTW-22 logic duplicated with print() side effect

**ID:** R-004
**Severity:** MEDIUM
**Affected modules:** M-001
**Threatened invariants:** IC-4

The RTW-22 disposition override is implemented at two locations in batch.py (lines 422–431
and 438–443). The first block is guarded by `if "dispositionid" in df.columns`, uses exact
string comparison (no strip), and fires a `print()` to stdout for each matched row. The
second block runs unconditionally via `_col()` with str-strip normalisation and does not
touch `sold`.

When `dispositionid` is present, both blocks run — `btd_flag` is written twice for RTW-22
rows; `sold` is only set by the first block. The `print()` side effect is inappropriate for
library code — it pollutes logs in every consumer (ML batch, API serving) and may cause
issues in log-aggregation pipelines.

Cleanup of the duplication risks breaking IC-4 (btd_flag unconditionally present in output),
which is an emergent side effect of the second block.

**Action:** Consolidate RTW-22 logic into one block; remove print(); preserve IC-4 explicitly
rather than relying on the duplication side effect.

---

## R-005 — Parity integration test exists only as .pyc — not runnable from source

**ID:** R-005
**Severity:** MEDIUM
**Affected modules:** M-001, M-002
**Source:** INTAKE_SUMMARY.md Pain Point #1

`tests/integration/test_parity.py` is present as a compiled `.pyc` only; the source file
is not in the working tree. The smoke-test coverage of the full pipeline end-to-end is
therefore not reviewable, not runnable from source, and not maintainable. No regression
guard exists to detect silent changes to the 29 output columns across package updates.

**Action:** Restore or rewrite the parity integration test from source; add it to the
standard test run.

---

## R-006 — Consumer version alignment unconfirmed — train/serve skew reintroduction possible

**ID:** R-006
**Severity:** HIGH
**Affected modules:** M-001
**Threatened invariants:** IC-12
**Source:** INTAKE_SUMMARY.md Pain Point #4

The ML pipeline and the Global Model API are two separate consumers of this package. Whether
they pin or float the same version is NOT DETERMINABLE FROM SOURCE. A version mismatch —
where one consumer pins an older version — would cause the 29 feature columns to diverge
between training and serving, reintroducing the original train/serve skew this package was
built to eliminate. IC-12 is the primary architectural invariant of this package; R-006
represents its primary threat.

**Action:** Confirm that both consumers pin or derive from the same version specification;
establish a coordination procedure for version upgrades across both consumers simultaneously.

---

## R-007 — No coverage configuration — test quality thresholds undefined

**ID:** R-007
**Severity:** LOW
**Source:** INTAKE_SUMMARY.md Pain Point #2

No `pytest.ini`, `setup.cfg [tool:pytest]`, or `pyproject.toml` coverage section found.
Coverage thresholds, exclusions, and reporting format are undefined. The absence of minimum
coverage enforcement means regressions in test coverage are not surfaced in CI.

**Action:** Add coverage configuration with a minimum threshold appropriate to the current
test suite coverage level; run coverage reporting in CI.

---

## R-008 — app_source string "None" default — truthy trap for API consumers

**ID:** R-008
**Severity:** MEDIUM
**Affected modules:** M-001
**Threatened invariants:** IC-9

`app_source` uses the string `"None"` (truthy) as the default for leads with a non-null
user agent where no app signal was detected, and Python `None` (falsy) only for leads with
a null user agent. An API consumer that checks `if not row["app_source"]` to detect the
"no app" case will silently misclassify all non-null-UA, non-app leads as having an
unknown UA. This is a silent breaking change in documentation rather than in code — nothing
raises, nothing logs.

**Action:** Document this semantic explicitly in the public API contract; consider changing
the default to an empty string `""` or a distinct sentinel after coordinating with consumers.

---

## R-009 — versium_creditrating valid values not declared in constants

**ID:** R-009
**Severity:** LOW
**Affected modules:** M-001, M-004

The valid vocabulary for `versium_creditrating` (`"A"`, `"B"`, `"C"`, `"D"`) is not
declared in M-004 (`constants.py`) alongside the other regex patterns. The pattern is
inline-only in `transform_batch` (batch.py:94). A consumer checking categorical values
against a declared set has no authoritative reference. A silent change to the regex changes
the valid set without any schema-level notification.

**Action:** Move the valid-values set to `constants.py` as a named constant; reference it
in M-001 and in any downstream column documentation.

---

## R-010 — NO_COMMENT_TEXT two-space sentinel fragility

**ID:** R-010
**Severity:** MEDIUM
**Affected modules:** M-001, M-004

`constants.NO_COMMENT_TEXT` contains a two-space sequence between sentences (a specific
copy of the boilerplate "no comment" value from upstream lead data). Any upstream whitespace
normalisation — trimming double spaces to single — would silently break the sentinel match.
Records that previously matched as "no comment present" would be reclassified as
`commentpresent = 1`, inflating the comment-present signal for affected records without
error or warning.

**Action:** Verify that upstream lead data always preserves the two-space sequence or
normalize the sentinel match to be whitespace-insensitive (e.g., `re.sub(r'\s+', ' ', ...)`
before comparison).

---

## R-011 — _col() silent null promotion — misspelled column silently produces NaN

**ID:** R-011
**Severity:** MEDIUM
**Affected modules:** M-001
**Threatened invariants:** IC-1

The `_col()` helper returns an all-NaN Series for any column name not present in the
DataFrame, whether absent intentionally or due to a misspelled column name. A typo in a
column reference in batch.py — or a silent rename in the upstream schema — produces all-NaN
output for the affected feature group without any warning. IC-1 is intentionally designed
this way for tolerance, but there is no development-time guard to distinguish "intentionally
missing" from "incorrectly named."

**Action:** Consider adding a debug-mode flag or a development assertion that warns when
a named column is expected but absent; document expected input column names explicitly.

---

## R-012 — M-002 hardcoded column lists — ML training feature set fragile to column additions

**ID:** R-012
**Severity:** MEDIUM
**Affected modules:** M-002

`preprocess_raw_dataset` hardcodes three column lists (bool_cols, num_cols, cat_cols) in
the function body. New ML training columns must be manually added to the correct list.
An omission means the new column receives no type coercion, silently passing through as
its raw pandas type into the ML training DataFrame. A column placed in the wrong list
(e.g., a numeric column added to bool_cols) silently coerces to 0/1 with no error.

**Action:** Document the column-list maintenance requirement in the function's inline
documentation; consider deriving lists from the transform_batch output schema rather than
hardcoding.

---

## R-013 — tldextract PSL staleness — new TLDs may be misclassified in production

**ID:** R-013
**Severity:** LOW
**Affected modules:** M-001
**Integration point:** IP-003

tldextract maintains a local cache of the Mozilla Public Suffix List and may attempt to
refresh it on first use. Whether PSL refresh is enabled or permitted in the production
deployment environment is NOT DETERMINABLE FROM SOURCE. A stale PSL would cause new TLDs
or new public suffixes to be misclassified — `page_root_domain` would contain an incorrect
domain extraction for affected URLs. This is a silent quality degradation with no error
signal.

**Action:** Document the PSL refresh policy requirement; verify whether the production
container environment permits outbound PSL fetch or whether a pre-baked PSL should be
bundled.

---

## R-014 — IC-12 cross-repo enforcement gap — no automated guard against consumer re-implementation

**ID:** R-014
**Severity:** HIGH
**Affected modules:** M-001
**Threatened invariants:** IC-12

IC-12 (the architectural invariant that `transform_batch` is the sole canonical feature
implementation) cannot be enforced by this package. A consumer that re-implements any of
the 29 feature columns in its own repository reintroduces train/serve skew without
triggering any error in this package. There is no cross-repository lint rule, import check,
or CI gate that would flag such a re-implementation.

**Action:** Establish a formal architectural decision record (ADR) or contract document
that prohibits consumer-side feature reimplementation; consider a cross-repo lint check
as a CI gate in the ML pipeline and Global Model API repositories.

---

## R-015 — M-002 boolean coercion maps null to 0 — null-as-unknown is not representable

**ID:** R-015
**Severity:** MEDIUM
**Affected modules:** M-002

`preprocess_raw_dataset` coerces boolean columns to `0/1` int. The coercion maps both
null (unknown) and zero (false) to `0`, making null and false indistinguishable in the ML
training set. For columns where null means "we don't have this data" (rather than "false"),
this silently biases the training label distribution.

**Action:** Review each boolean column in the list to determine whether null-as-false is
semantically correct; for columns where null is semantically distinct from false, preserve
nulls via nullable Int8 or a separate null-indicator column.

---

## Summary Table

| ID | Risk (brief) | Severity | Modules | Integration Point | Threatened Invariants |
|---|---|---|---|---|---|
| R-001 | pgeocode in hot path — no exception handling, no singleton | CRITICAL | M-001 | IP-001 | IC-2, IC-3 |
| R-002 | TimezoneFinder exception propagates; STATE_TZ fallback unreachable on init failure | HIGH | M-001 | IP-002 | IC-3, IC-14 |
| R-003 | record_to_dict returns all columns — uncontrolled API response shape | HIGH | M-003 | — | IC-3 (indirectly) |
| R-004 | RTW-22 logic duplicated with print() side effect | MEDIUM | M-001 | — | IC-4 |
| R-005 | Parity integration test .pyc only — not runnable from source | MEDIUM | M-001, M-002 | — | — |
| R-006 | Consumer version alignment unconfirmed — train/serve skew reintroduction possible | HIGH | M-001 | — | IC-12 |
| R-007 | No coverage configuration — test thresholds undefined | LOW | — | — | — |
| R-008 | app_source string "None" default — truthy trap for API consumers | MEDIUM | M-001 | — | IC-9 |
| R-009 | versium_creditrating values not declared in constants | LOW | M-001, M-004 | — | — |
| R-010 | NO_COMMENT_TEXT two-space sentinel fragility | MEDIUM | M-001, M-004 | — | — |
| R-011 | _col() silent null promotion — misspelled column silently produces NaN | MEDIUM | M-001 | — | IC-1 |
| R-012 | M-002 hardcoded column lists — ML training feature set fragile | MEDIUM | M-002 | — | — |
| R-013 | tldextract PSL staleness — new TLDs may be misclassified | LOW | M-001 | IP-003 | — |
| R-014 | IC-12 cross-repo enforcement gap — no guard against consumer re-implementation | HIGH | M-001 | — | IC-12 |
| R-015 | M-002 boolean coercion maps null to 0 — null-as-unknown not representable | MEDIUM | M-002 | — | — |
