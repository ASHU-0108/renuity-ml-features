# ANNOTATION_CHECKLIST.md — renuity-ml-features
Produced by: BCE Adapter Pipeline Stage 3 (CD)
Date: 2026-05-06
Version: 1.0.6

Source artifacts read:
- discovery/INTAKE_SUMMARY.md
- discovery/TOPOLOGY.md
- discovery/MODULE_CONTRACTS.md
- discovery/INTEGRATION_CONTRACTS.md
- discovery/INVARIANT_CATALOGUE.md
- discovery/RISK_REGISTER.md
- docs/INVARIANTS.md — ABSENT (see P3-S3-007)
- docs/ARCHITECTURE.md — ABSENT (see P3-S3-008)

---

## Schema Validation — CHECK 0

Schema validation PASS — all relationship fields use ID references.

Verified:
- TOPOLOGY.md A02 Module Roster: M-001 through M-004 assigned ✓
- TOPOLOGY.md A02 Internal Call Table: all edges use M-NNN --[CALLS/IMPORTS]--> M-NNN format ✓
- TOPOLOGY.md A03: IP-001, IP-002, IP-003 assigned to all external systems ✓
- MODULE_CONTRACTS.md: Callers fields use M-NNN or NOT_DETERMINABLE; Calls and Integration Points Used fields use M-NNN, IP-NNN, or None ✓
- INVARIANT_CATALOGUE.md: Owning module and Enforcing modules fields use M-NNN throughout ✓
- INTEGRATION_CONTRACTS.md: All three records start with IP-NNN; Called by fields use M-NNN ✓
- RISK_REGISTER.md: All affected module fields use M-NNN; threatened invariant fields use IC-N ✓
- DOMAIN_MODEL.json: Sparse stub — no entity IDs to validate ✓

Proceeding to CHECK 1.

---

## Checklist Items

---

## CON-S3-001 · pgeocode instantiation model contradicts between TOPOLOGY and MODULE_CONTRACTS (CROSS_ARTIFACT)

**Severity:** P1
**Type:** CONTRADICTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** CROSS_ARTIFACT (TOPOLOGY.md ↔ MODULE_CONTRACTS.md)
**Section:** TOPOLOGY.md A01 Layer: Pipeline; MODULE_CONTRACTS.md M-001 Known Fragility #1

**Observation:** TOPOLOGY.md A01 states: "Side effects: lazy initialisation of `pgeocode.Nominatim`
(network-capable) and `TimezoneFinder` singleton (disk I/O) on first relevant call." The phrase
"lazy initialisation... on first relevant call" groups pgeocode with TimezoneFinder and implies
singleton behaviour — instantiated once, reused thereafter. MODULE_CONTRACTS.md M-001 Known
Fragility #1 explicitly states: "pgeocode in hot path — no error handling, no lazy module-level
caching." These two descriptions of the same runtime behaviour are contradictory: TOPOLOGY implies
pgeocode is lazily cached; MODULE_CONTRACTS asserts it is not.

**Risk for planning:** Any engineer reading TOPOLOGY.md will believe pgeocode incurs at most one
initialisation cost per process, matching the TimezoneFinder singleton. This misjudgement would
cause underestimation of the cold-start latency risk (R-001) and could lead to a decision not to
add a module-level singleton. The contradiction may also obscure the actual performance profile
when reviewing the R-001 remediation approach.

**Recommended action:** Update TOPOLOGY.md A01 to distinguish the two behaviours: TimezoneFinder
uses a module-level lazy singleton (`_TF`, batch.py:29–37); pgeocode.Nominatim is instantiated
inline on each qualifying call (batch.py:71) with no module-level caching. The word "singleton"
should not be applied to pgeocode in any artifact until a singleton is actually implemented.

**Engineer action required:** Confirm which description is correct from current source (batch.py
lines 29–37 and 71). Update TOPOLOGY.md A01 to match source. Mark resolved.

**STATUS:** OPEN

---

## P1-S3-001 · Consumer version alignment NDF — affects IC-12 (primary architectural invariant) (RISK_REGISTER)

**Severity:** P1
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** RISK_REGISTER.md
**Section:** R-006

**Observation:** R-006 records that whether the ML pipeline and Global Model API pin or float the
same version of this package is NOT DETERMINABLE FROM SOURCE. This is not a secondary concern:
IC-12 — "transform_batch is the single canonical implementation of all 29 feature columns" — is
the primary architectural invariant of this package. It exists because both consumers previously
maintained independent implementations that drifted. A version mismatch between consumers
reintroduces the same drift problem the package was built to eliminate. The NOT DETERMINABLE
status of this risk means the current compliance state of the most critical invariant is unknown.

**Risk for planning:** If either consumer is pinned to a different version at the time of an
enhancement, the enhancement's feature column changes will apply to one consumer but not the other,
producing silent train/serve skew. The package cannot detect or prevent this. No enhancement to any
of the 29 output columns is safe to ship until version alignment is confirmed.

**Recommended action:** Confirm with both consumer teams (ML pipeline and Global Model API) which
version each currently pins or floats. Record the result — either update R-006 as resolved or
escalate to a sprint blocker if misalignment is found. Establish a coordination procedure for
simultaneous version bumps before the first enhancement is planned.

**Engineer action required:** Query both consumer repositories for their `renuity-ml-features`
version specification. Report whether they match. Sign off or resolve R-006 accordingly.

**STATUS:** OPEN

---

## P2-S3-001 · IC-4 btd_flag unconditional creation — intent not determinable (INVARIANT_CATALOGUE)

**Severity:** P2
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** INVARIANT_CATALOGUE.md
**Section:** IC-4

**Observation:** IC-4 documents that `btd_flag` is always present in transform_batch output
regardless of whether the caller supplied `dispositionid`. INVARIANT_CATALOGUE.md states: "Whether
this was intentional is NOT DETERMINABLE FROM SOURCE — it may be an accidental side effect of the
duplication." The invariant is currently maintained by the side effect of the duplicated RTW-22
block (batch.py:438–443). If R-004 (RTW-22 deduplication) is addressed, the engineer implementing
the fix must know whether this unconditional btd_flag creation is a required contract or an
accident.

**Risk for planning:** If the RTW-22 deduplication (R-004) is addressed without first resolving
this question, there is a ~50% chance the fix will silently break IC-4 — removing btd_flag from
outputs where no dispositionid was supplied. Any consumer relying on btd_flag always being present
would receive a KeyError with no warning from this package.

**Recommended action:** The original author of the RTW-22 block should confirm: was btd_flag
unconditionally present in the output a deliberate contract guarantee, or an accident? If
deliberate, the invariant should be preserved explicitly (not via duplication) in R-004
remediation. If accidental, the invariant should be deprecated in coordination with consumers.

**Engineer action required:** Provide a human annotation confirming whether IC-4 is an intentional
contract. Record as HAR-001 in discovery/annotations/.

**STATUS:** OPEN

---

## P2-S3-002 · IP-001 pgeocode pre-cache policy in deployment not determinable (INTEGRATION_CONTRACTS)

**Severity:** P2
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** INTEGRATION_CONTRACTS.md
**Section:** IP-001 Gaps

**Observation:** Whether the production deployment environment pre-caches the GeoNames dataset
(pgeocode's local data store) is NOT DETERMINABLE FROM SOURCE. This directly affects the severity
of R-001. If the dataset is pre-cached in container images, cold-start latency risk is bounded and
R-001 remediation is primarily about error handling. If it is not pre-cached, a cold-start container
will make an outbound network request on the first qualifying `transform_batch` call — adding
unbounded latency and creating a hard dependency on outbound internet access from the serving
environment.

**Risk for planning:** Without this information, the remediation plan for R-001 cannot be
fully scoped. A fix that adds error handling without pre-warming will still be vulnerable to
unbounded cold-start latency. A fix that adds a module-level singleton without pre-warming will
still require a network call on the first API request in a cold container.

**Recommended action:** Confirm with the infrastructure/DevOps team whether the GeoNames dataset
is pre-cached in the production container image (or mounted as a volume), or whether pgeocode
fetches it at runtime. Document the answer in INTEGRATION_CONTRACTS.md IP-001 and RISK_REGISTER
R-001.

**Engineer action required:** Query the deployment team for the container image build process.
Confirm whether `~/.cache/pgeocode/` (or OS-equivalent) is pre-populated in production containers.

**STATUS:** OPEN

---

## P2-S3-003 · IP-003 tldextract PSL refresh policy in production not determinable (INTEGRATION_CONTRACTS)

**Severity:** P2
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** INTEGRATION_CONTRACTS.md
**Section:** IP-003 Gaps

**Observation:** Whether tldextract is permitted to refresh the Mozilla Public Suffix List in the
production deployment environment is NOT DETERMINABLE FROM SOURCE. tldextract may issue an outbound
HTTP request to fetch an updated PSL on first use or on a timed refresh cycle. If the production
environment allows this, the fetch happens silently inside `transform_batch` with no latency budget
or error handling. If it is blocked, tldextract falls back to a bundled PSL that may be stale.

**Risk for planning:** A stale PSL would silently misclassify URLs with new TLDs or public suffixes
in `page_root_domain`. An unexpected outbound PSL fetch from the serving container would add
latency to `transform_batch` calls and could fail in restricted egress environments. Neither
outcome produces an error or warning.

**Recommended action:** Confirm with the infrastructure/DevOps team whether production containers
permit outbound access for tldextract PSL refresh, and whether tldextract is configured to update
or to use the bundled list. Document in INTEGRATION_CONTRACTS.md IP-003.

**Engineer action required:** Query deployment configuration. Confirm tldextract refresh behaviour
in production. Update INTEGRATION_CONTRACTS.md and RISK_REGISTER R-013.

**STATUS:** OPEN

---

## P2-S3-004 · M-002 double numeric coercion behaviour — no invariant candidate (MODULE_CONTRACTS)

**Severity:** P2
**Type:** OPEN_QUESTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** MODULE_CONTRACTS.md
**Section:** M-002 Known Fragility #3

**Observation:** M-002 Known Fragility #3 states: "Double numeric coercion (Int64 then
pd.to_numeric) may downcast to float64 on columns with NaNs." The coercion sequence —
`pd.array(..., dtype="Int64")` followed by `pd.to_numeric(..., errors="coerce")` — produces an
output dtype that depends on whether NaNs are present in the column. When NaNs are present, the
result is float64; when absent, it may remain Int64. This means the output dtype of numeric columns
in `preprocess_raw_dataset` is non-deterministic at the column level and dependent on input data.
No invariant in INVARIANT_CATALOGUE.md captures this behaviour or its acceptable range.

**Risk for planning:** The ML pipeline trains on the output of `preprocess_raw_dataset`. If a
numeric feature column's dtype silently changes between Int64 and float64 depending on batch
content (e.g., during training vs. inference preprocessing), the model's learned representation
may be inconsistent. Downstream type checks in the ML pipeline could fail silently. Any enhancement
that adds a new numeric column to M-002 inherits this behaviour without knowing it is fragile.

**Recommended action:** Review whether the double coercion is intentional. If intentional, add an
invariant capturing the expected output dtype (float64 for all nullable numeric columns). If not,
simplify to a single coercion. Engineer should confirm the ML pipeline's tolerance for Int64 vs
float64.

**Engineer action required:** Confirm whether Int64 vs float64 output from M-002 is acceptable to
the ML pipeline. If acceptable, document as an invariant. If not, fix the coercion path.

**STATUS:** OPEN

---

## P2-S3-005 · M-002 recasts commentpresent to StringDtype — cross-module type assumption (MODULE_CONTRACTS)

**Severity:** P2
**Type:** OPEN_QUESTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** MODULE_CONTRACTS.md
**Section:** M-002 Known Fragility #4

**Observation:** M-002 Known Fragility #4 states: "`commentpresent` is cast to StringDtype despite
being a 0/1 int from transform_batch." IC-7 in INVARIANT_CATALOGUE.md guarantees that M-001
(transform_batch) always produces `commentpresent` as integer 0 or 1, never NaN. M-002
(preprocess_raw_dataset) then recasts it to pandas StringDtype, producing string values `"0"` and
`"1"`. Any ML pipeline code that receives `preprocess_raw_dataset` output and compares
`commentpresent` to an integer (e.g., `row["commentpresent"] == 1`) would fail silently —
returning False for all rows — without error. No invariant captures the cross-module type contract
for `commentpresent`.

**Risk for planning:** The ML pipeline consumes M-002 output. If any ML code performs an integer
equality check on `commentpresent`, it is silently broken. Any enhancement that adds a new
binary feature column to M-002's categorical list would inherit the same silent type-change
behaviour. This represents an undocumented semantic gap between the M-001 and M-002 output
contracts.

**Recommended action:** Confirm whether the ML pipeline uses `commentpresent` as an integer or
string. If it expects integer, remove `commentpresent` from M-002's categorical column list. If
it expects string, add an invariant noting that `commentpresent` is string `"0"`/`"1"` after
`preprocess_raw_dataset` (distinct from its integer form after `transform_batch`).

**Engineer action required:** Check ML pipeline code for commentpresent usage type. Resolve the
type contract and document as an invariant.

**STATUS:** OPEN

---

## P2-S3-006 · STATE_TZ multi-timezone states — no invariant and no risk entry (MODULE_CONTRACTS)

**Severity:** P2
**Type:** OPEN_QUESTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** MODULE_CONTRACTS.md
**Section:** M-004 Known Fragility #2

**Observation:** M-004 Known Fragility #2 states: "Multi-TZ states (TX, FL) mapped to a single
representative timezone; STATE_TZ is ZIP-centroid fallback only, not primary TZ source." Two
fragility gaps are present: (1) No invariant in INVARIANT_CATALOGUE.md documents that STATE_TZ is
a ZIP-centroid fallback of last resort — not a primary timezone source. An engineer reading only
the invariants could believe STATE_TZ provides accurate timezones. (2) No entry in RISK_REGISTER.md
captures the consequence: for leads from multi-timezone states (TX, FL) that lack valid ZIP
coordinates and where TimezoneFinder returns `None`, `submission_local_hour` and `timezone_match`
will be computed against the wrong timezone for some users.

**Risk for planning:** An enhancement that touches geo or timezone features would be planned
without knowing that STATE_TZ is a degraded-mode fallback with known inaccuracies for two large
US states. The misclassification is silent — the feature value is plausible-looking, not null.

**Recommended action:** (1) Add an invariant: "STATE_TZ is a ZIP-centroid-fallback-of-last-resort
— it applies only when both pgeocode and TimezoneFinder fail to produce a timezone. It is not a
primary timezone source." (2) Add a RISK_REGISTER entry for the multi-TZ state misclassification
risk.

**Engineer action required:** Confirm the fallback chain order (pgeocode → TimezoneFinder →
STATE_TZ). Add invariant and risk entry. Estimate prevalence of TX/FL leads with missing ZIP
coordinates.

**STATUS:** OPEN

---

## P3-S3-001 · IP-001 error handling NDF — risk fully captured in R-001 (TOPOLOGY)

**Severity:** P3
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** TOPOLOGY.md
**Section:** A03 IP-001 Error handling

**Observation:** TOPOLOGY.md A03 IP-001 Error handling field is marked NOT DETERMINABLE FROM
SOURCE — no try/except wraps the pgeocode calls. This NDF is fully captured and severity-classified
as CRITICAL in RISK_REGISTER R-001. Downgraded from default P2 because the risk consequences
and recommended remediation are already documented at appropriate severity.

**Recommended action:** No additional action beyond R-001 remediation. Close when R-001 is
resolved.

**Engineer action required:** None beyond R-001. Mark RESOLVED-INFORMATIONAL when R-001 is
addressed.

**STATUS:** OPEN

---

## P3-S3-002 · IP-002 error handling NDF — risk fully captured in R-002 (TOPOLOGY)

**Severity:** P3
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** TOPOLOGY.md
**Section:** A03 IP-002 Error handling

**Observation:** TOPOLOGY.md A03 IP-002 Error handling field is marked NOT DETERMINABLE FROM
SOURCE — no try/except wraps the TimezoneFinder calls. This NDF is fully captured and classified
as HIGH in RISK_REGISTER R-002. Downgraded from default P2 because the risk consequences and
recommended remediation are already documented.

**Recommended action:** No additional action beyond R-002 remediation. Close when R-002 is
resolved.

**Engineer action required:** None beyond R-002. Mark RESOLVED-INFORMATIONAL when R-002 is
addressed.

**STATUS:** OPEN

---

## P3-S3-003 · IP-003 production network NDF — risk fully captured in R-013 (TOPOLOGY)

**Severity:** P3
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** TOPOLOGY.md
**Section:** A03 IP-003 Network dependency

**Observation:** TOPOLOGY.md A03 IP-003 Network dependency notes that whether tldextract PSL
refresh is disabled in production containers is NOT DETERMINABLE FROM SOURCE. This NDF is captured
in RISK_REGISTER R-013 and in P2-S3-003 (which escalates the deployment policy question).
Downgraded from default P2 because P2-S3-003 fully covers the planning consequence.

**Recommended action:** Close when P2-S3-003 is resolved.

**Engineer action required:** None beyond P2-S3-003.

**STATUS:** OPEN

---

## P3-S3-004 · M-001/M-002/M-003 callers NDF — callers named in INTAKE_SUMMARY (MODULE_CONTRACTS)

**Severity:** P3
**Type:** NOT_DETERMINABLE
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** MODULE_CONTRACTS.md
**Section:** M-001 Callers, M-002 Callers, M-003 Callers

**Observation:** MODULE_CONTRACTS.md marks the Callers field as NOT DETERMINABLE FROM SOURCE for
M-001, M-002, and M-003. This is expected — caller identity is external to this package and cannot
be determined from source code alone. INTAKE_SUMMARY.md Section 8 (Consumers) identifies both
callers by name: ML pipeline (M-001, M-002) and Global Model API (M-001, M-003). The NDF is
appropriate for the field (source-code-only constraint) but is contextually resolved by
INTAKE_SUMMARY. Consolidated from three separate NDF entries.

**Recommended action:** No action required. The callers are documented in INTAKE_SUMMARY.md.
These NDFs reflect a correct code-inspection limitation, not a genuine information gap.

**Engineer action required:** None. Mark RESOLVED-INFORMATIONAL.

**STATUS:** OPEN

---

## P3-S3-005 · R-003 severity review — consider CRITICAL if API consumer passes PII columns (RISK_REGISTER)

**Severity:** P3
**Type:** OPEN_QUESTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** RISK_REGISTER.md
**Section:** R-003

**Observation:** R-003 (record_to_dict returns all columns) is classified HIGH. The risk is that
any column present in the caller's DataFrame — including all original input columns — is returned
in the API JSON response. The Global Model API receives a dict from the lead submission pipeline,
wraps it in a DataFrame, and calls transform_batch. If that incoming dict contains PII fields
(email address, name, phone number, address) or internal scoring fields that should not be
returned to the API caller, they would be silently included in the response. In that scenario,
HIGH is under-rated; CRITICAL would be appropriate.

**Recommended action:** Confirm with the Global Model API team what columns are present in the
dict they pass to transform_batch. If PII or confidential fields are present in the input, elevate
R-003 to CRITICAL and accelerate remediation.

**Engineer action required:** Review the Global Model API's dict construction to determine which
columns are passed. Report whether PII or confidential columns are included.

**STATUS:** OPEN

---

## P3-S3-006 · R-006 severity review — consider CRITICAL (reintroduction of original problem) (RISK_REGISTER)

**Severity:** P3
**Type:** OPEN_QUESTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** RISK_REGISTER.md
**Section:** R-006

**Observation:** R-006 (consumer version alignment unconfirmed) is classified HIGH. IC-12 — the
invariant that transform_batch is the single canonical feature implementation — is the primary
architectural invariant, present because prior divergence produced measurable train/serve skew.
A consumer version mismatch does not partially reintroduce the problem; it fully reintroduces it.
The package then provides false safety — both consumers believe they share the same feature logic,
but they do not. This is the worst-case outcome of a version alignment failure. CRITICAL may be
more accurate than HIGH.

**Recommended action:** After confirming consumer version alignment (P1-S3-001), revisit
R-006 severity. If any misalignment history exists or if version bumps are uncoordinated,
elevate to CRITICAL.

**Engineer action required:** None immediately. Revisit after P1-S3-001 is resolved.

**STATUS:** OPEN

---

## P3-S3-007 · docs/INVARIANTS.md absent — no cross-check reference for INVARIANT_CATALOGUE (CROSS_ARTIFACT)

**Severity:** P3
**Type:** OPEN_QUESTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** CROSS_ARTIFACT
**Section:** CHECK 6 — Cross-Artifact Consistency Check

**Observation:** `docs/INVARIANTS.md` does not exist in the repository. Stage 3 Check 6 requires
cross-checking INVARIANT_CATALOGUE.md against this file. Without it, INVARIANT_CATALOGUE.md is the
sole record of all system invariants — it cannot be validated against any independent source.
There is no documented cross-check that would surface an invariant omitted from the catalogue.

**Recommended action:** If `docs/INVARIANTS.md` is expected (e.g., it existed in a prior version
or is referenced in other team documentation), restore it. If it was never maintained, note that
INVARIANT_CATALOGUE.md in discovery/ is the authoritative and only source.

**Engineer action required:** Confirm whether docs/INVARIANTS.md is expected to exist. Update
INTAKE_SUMMARY.md or add a note to INVARIANT_CATALOGUE.md if this package has no separate
invariant documentation outside the BCE artifacts.

**STATUS:** OPEN

---

## P3-S3-008 · docs/ARCHITECTURE.md absent — no cross-check reference for TOPOLOGY and MODULE_CONTRACTS (CROSS_ARTIFACT)

**Severity:** P3
**Type:** OPEN_QUESTION
**Source:** STAGE3_REVIEW
**Surfaced by:** CD
**Artifact:** CROSS_ARTIFACT
**Section:** CHECK 6 — Cross-Artifact Consistency Check

**Observation:** `docs/ARCHITECTURE.md` does not exist in the repository. Stage 3 requires
cross-checking TOPOLOGY.md and MODULE_CONTRACTS.md against this file. TOPOLOGY.md and
MODULE_CONTRACTS.md are therefore the primary architecture documentation for this package —
no external reference document exists against which to validate them.

**Recommended action:** If no architecture documentation is expected, note this explicitly in
INTAKE_SUMMARY.md or TOPOLOGY.md. If architecture documentation is planned, it should be produced
from TOPOLOGY.md (not independently) to prevent divergence.

**Engineer action required:** Confirm whether architecture documentation is expected. If not,
mark RESOLVED-INFORMATIONAL.

**STATUS:** OPEN

---

## Cross-Artifact Consistency Check

**Last run:** 2026-05-06 **By:** CD

| Check | Status | Notes |
|---|---|---|
| All invariants in INVARIANT_CATALOGUE.md match INVARIANTS.md | FAIL | docs/INVARIANTS.md does not exist — cross-check not possible; see P3-S3-007 |
| All module names in MODULE_CONTRACTS.md match TOPOLOGY.md | PASS | M-001 through M-004 consistent across both artifacts |
| All external systems in INTEGRATION_CONTRACTS.md match TOPOLOGY.md A03 | PASS | IP-001, IP-002, IP-003 present and consistent in both artifacts |
| All risks in RISK_REGISTER.md reference correct source artifacts | PASS | All M-NNN and IC-N references verified against source artifacts |
| INTAKE_SUMMARY.md open questions accounted for in artifacts | PASS | All five Pain Points mapped: #1→R-005, #2→R-007, #3→R-001, #4→R-006, #5→R-003/M-003 |
| Entity names in DOMAIN_MODEL.json consistent with domain terminology in INVARIANT_CATALOGUE.md and MODULE_CONTRACTS.md | N/A | DOMAIN_MODEL.json is a sparse stub — no data layer present |

---

## Stage 3 Completeness Summary — 2026-05-06
Produced by: BCE Adapter Pipeline Stage 3 (CD)

P1 items: 1 — must be SIGNED-OFF or RESOLVED before Stage 3 completes
P2 items: 6 — tracked, resolve before first enhancement
P3 items: 8 — informational backlog
CON items: 1 — contradictions (default P1)
Total items: 16

Consistency check: FAIL — 1 failure (docs/INVARIANTS.md absent)

Stage 3 is complete when all P1 items (P1-S3-001) and CON items (CON-S3-001) are
SIGNED-OFF or RESOLVED by the engineer.

**Stage 3 Close-Out Step — Graph Construction (mandatory)**
After all P1 and CON items are SIGNED-OFF or RESOLVED: run the graph construction
prompt in CC (Section 11.8 of bce_core.md). Trigger phrase: "Build system graph".
Output: `discovery/SYSTEM_GRAPH.json`. Stage 3 is not complete until SYSTEM_GRAPH.json
is committed to discovery/.

---

## Resolution Log

| Item ID | Resolution type | Resolved by | Date | Evidence |
|---|---|---|---|---|
| CON-S3-001 | RESOLVED | Ashutosh Singh | 2026-05-06 | TOPOLOGY.md A01 line corrected — pgeocode inline instantiation distinguished from TimezoneFinder singleton |
| P1-S3-001 | ACCEPTED AS OPEN | Ashutosh Singh | 2026-05-06 | R-006 in Risk Register; consumer version check required as post-BCE sprint action |
| P3-S3-007 | RESOLVED-INFORMATIONAL | Ashutosh Singh | 2026-05-06 | docs/INVARIANTS.md is a post-BCE deliverable; INVARIANT_CATALOGUE.md is current source of truth |

---

## Engineer Sign-off — Stage 3

Engineer sign-off: Ashutosh Singh — 2026-05-06
CON-S3-001: RESOLVED — TOPOLOGY.md IP-001 corrected; pgeocode inline instantiation distinguished from TimezoneFinder singleton
P1-S3-001: ACCEPTED AS OPEN — R-006 in Risk Register; consumer version check required as post-BCE sprint action
Consistency check FAIL: ACCEPTED — docs/INVARIANTS.md is a post-BCE deliverable; INVARIANT_CATALOGUE.md is current source of truth
Stage 3 approved to proceed to graph construction.
