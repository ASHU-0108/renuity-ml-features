# ID_REGISTRY.md — renuity-ml-features

Produced by: BCE Stage 2 Session A (CC)
Date: 2026-05-05

This file is the sequential log of every ID assigned across both the system graph and domain model graphs. Do not edit directly. Append new rows when new IDs are assigned at Session F03 (E-NNN, A-NNN, SV-NNN, SVV-NNN, REL-NNN) or at sprint close-out.

---

## Module IDs (M-NNN)

Assigned: BCE Stage 2 Session A — 2026-05-05

| ID    | Type   | Name                   | Source File                                    | Graph             | Session   |
| ----- | ------ | ---------------------- | ---------------------------------------------- | ----------------- | --------- |
| M-001 | Module | transform_batch        | renuity_ml_features/pipeline/batch.py          | SYSTEM_GRAPH.json | Session A |
| M-002 | Module | preprocess_raw_dataset | renuity_ml_features/pipeline/batch.py          | SYSTEM_GRAPH.json | Session A |
| M-003 | Module | record_to_dict         | renuity_ml_features/pipeline/__init__.py | SYSTEM_GRAPH.json | Session A |
| M-004 | Module | constants              | renuity_ml_features/constants.py               | SYSTEM_GRAPH.json | Session A |

---

## Integration Point IDs (IP-NNN)

Assigned: BCE Stage 2 Session A — 2026-05-05

| ID     | Type             | Name                               | Source File                                       | Graph             | Session   |
| ------ | ---------------- | ---------------------------------- | ------------------------------------------------- | ----------------- | --------- |
| IP-001 | IntegrationPoint | pgeocode / US Postal Dataset       | renuity_ml_features/pipeline/batch.py:71          | SYSTEM_GRAPH.json | Session A |
| IP-002 | IntegrationPoint | timezonefinder / Timezone Database | renuity_ml_features/pipeline/batch.py:36–37, 293 | SYSTEM_GRAPH.json | Session A |
| IP-003 | IntegrationPoint | tldextract / Public Suffix List    | renuity_ml_features/pipeline/batch.py:390–394    | SYSTEM_GRAPH.json | Session A |

---

## Risk IDs (R-NNN)

Assigned: BCE Stage 2 Session E — 2026-05-06

| ID    | Type     | Name                                                                               | Graph             | Session   |
| ----- | -------- | ---------------------------------------------------------------------------------- | ----------------- | --------- |
| R-001 | RiskItem | pgeocode in hot path — no exception handling, no singleton                        | SYSTEM_GRAPH.json | Session E |
| R-002 | RiskItem | TimezoneFinder exception propagates; STATE_TZ fallback unreachable on init failure | SYSTEM_GRAPH.json | Session E |
| R-003 | RiskItem | record_to_dict returns all columns — uncontrolled API response shape              | SYSTEM_GRAPH.json | Session E |
| R-004 | RiskItem | RTW-22 logic duplicated with print() side effect                                   | SYSTEM_GRAPH.json | Session E |
| R-005 | RiskItem | Parity integration test .pyc only — not runnable from source                      | SYSTEM_GRAPH.json | Session E |
| R-006 | RiskItem | Consumer version alignment unconfirmed — train/serve skew reintroduction possible | SYSTEM_GRAPH.json | Session E |
| R-007 | RiskItem | No coverage configuration — test thresholds undefined                             | SYSTEM_GRAPH.json | Session E |
| R-008 | RiskItem | app_source string "None" default — truthy trap for API consumers                  | SYSTEM_GRAPH.json | Session E |
| R-009 | RiskItem | versium_creditrating values not declared in constants                              | SYSTEM_GRAPH.json | Session E |
| R-010 | RiskItem | NO_COMMENT_TEXT two-space sentinel fragility                                       | SYSTEM_GRAPH.json | Session E |
| R-011 | RiskItem | _col() silent null promotion — misspelled column silently produces NaN            | SYSTEM_GRAPH.json | Session E |
| R-012 | RiskItem | M-002 hardcoded column lists — ML training feature set fragile                    | SYSTEM_GRAPH.json | Session E |
| R-013 | RiskItem | tldextract PSL staleness — new TLDs may be misclassified                          | SYSTEM_GRAPH.json | Session E |
| R-014 | RiskItem | IC-12 cross-repo enforcement gap — no guard against consumer re-implementation    | SYSTEM_GRAPH.json | Session E |
| R-015 | RiskItem | M-002 boolean coercion maps null to 0 — null-as-unknown not representable         | SYSTEM_GRAPH.json | Session E |

---

## Domain Model IDs (E-NNN, A-NNN, SV-NNN, SVV-NNN, REL-NNN)

Session F disposition: SPARSE STUB — no data layer present in this package. No domain model IDs will be assigned. See discovery/DOMAIN_MODEL.json (sparse stub) when produced at Session F.


## Invariant IDs (IC-N)

Assigned: BCE Stage 2 Session D — 2026-05-05

| ID    | Type      | Statement (brief)                                         | Graph             | Session   |
| ----- | --------- | --------------------------------------------------------- | ----------------- | --------- |
| IC-1  | Invariant | Missing input columns yield NaN, not exceptions           | SYSTEM_GRAPH.json | Session D |
| IC-2  | Invariant | Output row count equals input row count                   | SYSTEM_GRAPH.json | Session D |
| IC-3  | Invariant | All 29 output columns always present                      | SYSTEM_GRAPH.json | Session D |
| IC-4  | Invariant | btd_flag always present in output                         | SYSTEM_GRAPH.json | Session D |
| IC-5  | Invariant | months_since_phone_linked ≥ 0 or NaN                     | SYSTEM_GRAPH.json | Session D |
| IC-6  | Invariant | Binary flag columns always {0,1,NaN/NA}                   | SYSTEM_GRAPH.json | Session D |
| IC-7  | Invariant | commentpresent always 0 or 1, never NaN                   | SYSTEM_GRAPH.json | Session D |
| IC-8  | Invariant | submission_local_hour = -1 for date-only                  | SYSTEM_GRAPH.json | Session D |
| IC-9  | Invariant | app_source default is string "None" not Python None       | SYSTEM_GRAPH.json | Session D |
| IC-10 | Invariant | versium_creditrating always uppercase when non-null       | SYSTEM_GRAPH.json | Session D |
| IC-11 | Invariant | Caller DataFrame not mutated — copy-first                | SYSTEM_GRAPH.json | Session D |
| IC-12 | Invariant | transform_batch is sole canonical feature implementation  | SYSTEM_GRAPH.json | Session D |
| IC-13 | Invariant | zip_match normalises both sides to 5-digit                | SYSTEM_GRAPH.json | Session D |
| IC-14 | Invariant | TimezoneFinder singleton — instantiated once per process | SYSTEM_GRAPH.json | Session D |
| IC-15 | Invariant | ZIP "00000" excluded from pgeocode enrichment             | SYSTEM_GRAPH.json | Session D |
