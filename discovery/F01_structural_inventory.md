## F01 — Structural Inventory — renuity-ml-features
STAGE-F1-DRAFT: STRUCTURAL
SPARSE: NO DATA LAYER DETECTED

Produced by: BCE Stage 2 Session F01 (CC)
Date: 2026-05-05

---

## Pre-Condition Assessment

**Step 1 — Maintained metadata catalog:**
INTAKE_SUMMARY.md records no metadata catalog (AWS Glue, Unity Catalog, Collibra, Alation, Apache Atlas, or equivalent). `canonical_layer_boundary` is N/A. No catalog stub is warranted.

**Step 2 — Structural data layer check:**
No data layer is detectable in this repository. The following structural indicators were checked and none found:
- ORM model definitions (Django, SQLAlchemy, Prisma, Hibernate, ActiveRecord): absent
- Database migration scripts: absent
- Schema dump or DDL files: absent
- GraphQL schema: absent
- OpenAPI / JSON Schema: absent
- Seed data or fixture files defining entity structures: absent

**Determination:** SPARSE STUB. Session F produces no entity inventory, relationship inventory, constraint inventory, or divergence flags.

---

## Absence Explanation

`renuity-ml-features` is a stateless feature engineering library. It has no persistent data layer of its own. It receives pandas DataFrames as input, computes derived columns, and returns enriched DataFrames. No entities are persisted, no schema is owned, and no database is accessed. All "data" processed by this package is transient — it enters as function arguments and exits as return values.

The only structured data definitions in the codebase are:
- `constants.py` — compiled regex patterns, a state→timezone lookup dict, and a comment sentinel string. These are configuration constants, not domain entity definitions.
- Input column names referenced in `batch.py` — these are contracts on the DataFrame shape expected from upstream (ML pipeline CSV or API dict). They reflect the upstream system's schema, not a schema owned by this package.

A full domain model of the input data schema lives with the consumers (ML pipeline, Global Model API), not here.

---

## Entity Inventory

| Entity/Table Name | Columns | Types | Notes |
|---|---|---|---|
| — | — | — | No entities. No data layer present. |

## Relationship Inventory

| Relationship | Declaration Type | Source Entity | Target Entity | Notes |
|---|---|---|---|---|
| — | — | — | — | No relationships. No data layer present. |

## Constraint Inventory

| Entity | Constraint Type | Fields | Notes |
|---|---|---|---|
| — | — | — | No constraints. No data layer present. |

## Divergence Flags

| Flag ID | Source A | Source B | What Diverges | Notes |
|---|---|---|---|---|
| — | — | — | — | No sources to diverge. |

---

F01 complete. Sparse stub. F02 will also produce a sparse stub. F03 will produce a sparse DOMAIN_MODEL.json.
