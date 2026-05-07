## C02 — preprocess_raw_dataset
ID: M-002
Layer: pipeline
Source file: renuity_ml_features/pipeline/batch.py

---

**Module** — preprocess_raw_dataset
**ID** — M-002
**Layer** — pipeline
**Primary Responsibility** — Normalises raw dataset column types for ML model training by coercing boolean columns to 0/1 int, numeric columns to Int64/float, and categorical columns to pandas StringDtype; called by the ML pipeline consumer after transform_batch.

---

**Inputs**

`df` — `pd.DataFrame`; typically the output of `transform_batch`. All target columns are optional — columns not present in the DataFrame are silently skipped. No validation of column presence or type at entry.

Target columns by coercion type:

**Boolean columns** (coerced to 0/1 int):
`trestlephoneintelligenceisprepaid`, `trestlephoneintelligenceisvalid`, `btd_flag`, `appointment_set`, `lead_issued`, `sold`

Logic: `((df[c].notna()) & (df[c] != 0)).astype(int)` — any non-null, non-zero value becomes 1; null and zero become 0.

**Numeric columns** (coerced to Int64 if integer, then to float via pd.to_numeric):
`experian_creditscore`, `versium_creditscore`, `commentlength`, `trestlephoneintelligenceactivityscore`

Logic: if all non-null values are integer-valued (mod 1 == 0), cast to Int64 first; then `pd.to_numeric(errors="coerce")` — unparseable values become NaN.

**Categorical columns** (coerced to pandas StringDtype):
`commentpresent`, `division`, `ap_productname`, `district`, `srs_id`, `trestlephoneintelligencecarrier`, `trestlephoneintelligencecountrycode`, `trestlephoneintelligencecountryname`, `trestlephoneintelligencelinetype`, `trestlephoneintelligenceoutcome`

---

**Outputs**

Returns the input DataFrame (copied; original is not mutated) with type coercions applied to the columns listed above. All other columns are passed through unchanged.

No new columns are added. No columns are dropped. No column order change.

---

**Public Interface**

```python
def preprocess_raw_dataset(df: pd.DataFrame) -> pd.DataFrame
```

---

**Error Behaviour**

- Boolean coercion: `(df[c].notna()) & (df[c] != 0)` — will raise if column contains a type that does not support `!= 0` comparison (e.g. a column of complex objects). Not caught; propagates to caller.
- Numeric coercion: `pd.to_numeric(errors="coerce")` — all non-numeric values silently become NaN; no exception raised.
- Categorical coercion: `.astype("string")` — will raise `TypeError` for columns containing types that cannot be cast to StringDtype. Not caught.
- Column presence: missing columns silently skipped via `if c in df.columns` guard.

---

**Known Fragility**

1. **Column list is hardcoded.** The three column lists (`bool_cols`, `num_cols`, `cat_cols`) are literals in the function body. Adding a new column to the training pipeline requires editing this function directly. There is no configuration or extension point.
2. **Boolean coercion semantics are non-obvious.** `((notna) & (!= 0)).astype(int)` means: null → 0, zero → 0, any other value → 1. A null value and an explicit 0 are treated identically. This is correct for boolean flags but would silently misrepresent a column where null means "unknown" rather than "false."
3. **Double numeric coercion.** The `num_cols` coercion first checks `df[c].dropna() % 1 == 0` and casts to Int64, then immediately applies `pd.to_numeric(errors="coerce")`. The second call may downcast Int64 to float64, losing the nullable integer type if the column has NaNs. The intent appears to be Int64 for integer-valued columns, but the double-cast can undermine this.
4. **`commentpresent` is listed as categorical.** This column is produced by transform_batch as `int` (0 or 1). Casting it to StringDtype in preprocess_raw_dataset converts it from a numeric feature to a string — a potential model training issue if the model expects a numeric input.

---

**Change Impact**

- Changes to the column lists in this function affect ML model training inputs. There is no downstream change detection — a column added or removed here silently changes the feature set.
- The bool coercion logic for `btd_flag`, `sold`, `appointment_set`, `lead_issued` is ML-training-specific. These columns are not produced by transform_batch; they come from the upstream CSV and are irrelevant to the API serving path.

---

**Callers** — NOT DETERMINABLE FROM SOURCE (ML pipeline consumer only; not in this repo)
**Calls** — None (no cross-module calls at runtime; M-004 constants not used in this function body)
**Integration Points Used** — None
