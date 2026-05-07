## B01 — record_to_dict
ID: M-003
Layer: serving
Source file: renuity_ml_features/pipeline/__init__.py

---

**Module** — record_to_dict
**ID** — M-003
**Layer** — serving
**Primary Responsibility** — Converts a single pandas Series row (the first row of transform_batch output) to a JSON-safe dict by replacing float NaN and pd.NA with None.

---

**Inputs**

- `row` — pandas Series; expected to be `out.iloc[0]` where `out` is the return value of `transform_batch`. No type enforcement at the function boundary. Any pandas Series is accepted.
- No validation of column presence. No validation that the Series originates from transform_batch output.

---

**Outputs**

- Returns `dict` — all keys from `row.to_dict()` with NaN/NA values replaced by `None`.
- **Output scope is uncontrolled.** The returned dict contains every column present in the input Series — including all original input columns passed into `transform_batch` by the caller, not only the 29 feature columns. If the consumer called `transform_batch` on a DataFrame that had 40 input columns, the returned dict will have up to 69 keys (40 input + 29 feature). There is no column selection, allow-list, or projection step.
- **OPEN RISK — engineer-declared (2026-05-05):** The API team consumer's response payload scope is governed entirely by whatever columns were present in the caller's DataFrame. This is not documented contract behaviour — it is an implicit, uncontrolled pass-through. Changes to upstream DataFrame column count will silently alter the API response shape without any change to this package. This should be treated as a gap requiring explicit column selection or an allow-list in a future version.

---

**Public Interface**

```python
def record_to_dict(row) -> dict
```
- `row`: any pandas Series; no type annotation enforced
- Returns: `dict` with all Series keys; NaN/NA → None

No other public symbols in `pipeline/__init__.py` beyond the re-exported `transform_batch`, `preprocess_raw_dataset`, and `record_to_dict`.

---

**Error Behaviour**

- `row.to_dict()` — will raise `AttributeError` if `row` is not a pandas Series or dict-like object. Not caught; propagates to caller.
- `pd.isna(v)` — wrapped in try/except `(TypeError, ValueError)`; values that raise on `isna()` check are passed through unchanged. This handles non-scalar types (lists, dicts) embedded in cells without crashing.
- No other error handling present.

---

**Known Fragility**

1. **Uncontrolled output scope.** No column selection means the returned dict grows silently if the caller's DataFrame gains columns. A consumer test that asserts `len(result) == 29` will fail if upstream adds a column. A consumer test that asserts specific key presence will pass regardless of how many extra keys are present.
2. **No input validation.** Passing a DataFrame row directly (e.g. forgetting `.iloc[0]`) will silently produce a dict keyed by integers (column positions), not column names, because `DataFrame.to_dict()` has different behaviour than `Series.to_dict()`. This will not raise; it will produce a wrong-shaped output.
3. **NaN detection logic imports pandas inside the loop** (`import pandas as pd` at line 25 of __init__.py, inside the for loop). This is a minor inefficiency but not a correctness risk.

---

**Change Impact**

- Any change to this function's output key set or None-replacement logic directly affects the API team consumer's JSON response payload.
- Adding column selection here would be a breaking change for any consumer relying on input columns passing through.
- Removing the NaN→None conversion would break JSON serialisation for consumers using `json.dumps()`.

---

**Callers** — NOT DETERMINABLE FROM SOURCE (external consumers: Global Model API; not in this repo)
**Calls** — None at runtime (M-001 and M-002 are re-exported, not called)
**Integration Points Used** — None
