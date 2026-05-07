## A02 — Module Call Map — renuity-ml-features
Produced by: BCE Stage 2 Session A (CC)
Date: 2026-05-05

Source files read: renuity_ml_features/pipeline/batch.py, renuity_ml_features/pipeline/__init__.py, renuity_ml_features/constants.py, renuity_ml_features/__init__.py

---

## Module Roster — renuity-ml-features
Generated: 2026-05-05 by BCE Stage 2 Session A (CC)
Note: these IDs are permanent. Do not reassign at later sessions.

| ID | Module Name | Source File | Layer |
|---|---|---|---|
| M-001 | transform_batch | renuity_ml_features/pipeline/batch.py | pipeline |
| M-002 | preprocess_raw_dataset | renuity_ml_features/pipeline/batch.py | pipeline |
| M-003 | record_to_dict | renuity_ml_features/pipeline/__init__.py | serving |
| M-004 | constants | renuity_ml_features/constants.py | infra |

Notes:
- M-001 and M-002 co-locate in batch.py; they share a module-level import block and a lazy singleton (`_TF`) but have distinct responsibilities and are separated here per BCE module granularity rules.
- M-003 co-locates with the package re-export declarations in pipeline/__init__.py. Its sole responsibility is single-row serialisation; it does not call M-001 or M-002 at runtime.
- M-004 is a pure data module (compiled regex, lookup dicts, sentinel string). No callable behaviour.

---

## Section 1 — Internal Call Table

Cross-module calls only. Calls between helper functions within the same file are excluded.

| Edge | Call Site (file:line) | Sync/Async |
|---|---|---|
| M-001 --[CALLS]--> M-004 | pipeline/batch.py:19–26 (module-level import; RE_EXP_SCORE, RE_VER_SCORE, RE_DEBUG_ZIP used at lines 88–101; STATE_TZ / US_TIMEZONES used at lines 311–312, 360–362; NO_COMMENT_TEXT used at line 405) | S |
| M-003 --[IMPORTS]--> M-001 | pipeline/__init__.py:2 (re-export; structural dependency — module fails to load if M-001 is unavailable) | S |
| M-003 --[IMPORTS]--> M-002 | pipeline/__init__.py:2 (re-export; structural dependency — module fails to load if M-002 is unavailable) | S |

Notes:
- M-002 (`preprocess_raw_dataset`) does not reference any M-004 symbol in its function body; the shared module-level import in batch.py makes the constants available but M-002 uses none of them directly.
- M-003 (`record_to_dict`) does not call M-001 at runtime. The consumer calls transform_batch and passes the result to record_to_dict. The IMPORTS edge above records the structural re-export only.

---

## Section 2 — Startup Sequence

This package is a library, not a service process. The startup sequence below describes the lazy initialisation that occurs on the consumer's first import and first function call. There is no independent process startup.

| Step | Module (M-NNN) | Action | Failure Mode |
|---|---|---|---|
| 1 | M-003, M-001, M-002, M-004 | Consumer imports `from renuity_ml_features.pipeline import transform_batch` — Python loads pipeline/__init__.py → imports batch.py → imports constants.py → compiles all regex patterns in M-004 | STARTUP-FATAL: any import or regex compilation error propagates to the consumer and prevents all package use |
| 2 | M-001 | First `transform_batch` call where input rows have missing ZIP lat/lon → `pgeocode.Nominatim("us")` instantiated inline (batch.py:71) — may trigger network download of US postal dataset if local cache absent | NON-FATAL: rows with un-resolvable ZIPs propagate NaN for all geo features; transform_batch does not raise |
| 3 | M-001 | First timezone feature computation within transform_batch → `_get_timezone_finder()` called (batch.py:293) → `TimezoneFinder()` singleton instantiated — disk I/O to read timezone boundary database | NON-FATAL: if TimezoneFinder raises, the exception propagates up and aborts the current transform_batch call; no internal catch |

---

## Section 3 — Async Boundaries

None. All operations in this package are synchronous. No threads, queues, futures, or async/await constructs are present.
