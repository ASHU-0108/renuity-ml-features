# renuity_ml_features/transformations/google_ids.py
"""
Google ID normalisation — convert float64 artefacts to clean strings.
Handles BOTH scalar (API) and vectorized (ML pandas) inputs.

The float issue arises when pandas reads integer IDs from CSV/parquet and
infers float64 due to NaN values: 123456.0 → "123456".
Non-numeric template strings like "{adgroupid}" are preserved as-is.
"""

import logging
from typing import Any, Optional

from ._utils import _check_mode, _is_missing

logger = logging.getLogger(__name__)

GOOGLE_ID_COLUMNS = [
    "google_ad_group_id",
    "google_adwords_id",
    "google_creative_id",
    "google_form_id",
]


# ============================================================
# PUBLIC API
# ============================================================

def convert_google_id_value(value: Any) -> Optional[str]:
    """
    Convert a single Google ID value from float/int to a clean string.

    Rules:
      - None / NaN → None
      - Numeric (int or float) → str(int(float(value)))  e.g. 123456.0 → "123456"
      - Non-numeric string     → kept as-is              e.g. "{adgroupid}"

    Args:
        value: raw value from API record or DataFrame cell

    Returns:
        str | None
    """
    if _is_missing(value):
        return None
    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        s = str(value).strip()
        return s if s else None


def convert_google_ids(data, mode="auto"):
    """
    Convert Google ID columns from float64 artefacts to clean strings.

    Args:
        data: dict (scalar — full lead record) or pd.DataFrame (vectorized)
        mode: "auto", "scalar", or "vectorized"

    Returns:
        dict with updated Google ID keys  (scalar)
        pd.DataFrame with updated columns (vectorized) — only present columns modified
    """
    # For scalar mode, `data` is a dict — check mode based on type
    if mode == "auto":
        mode = "vectorized" if data.__class__.__name__ == "DataFrame" else "scalar"

    # 1. VECTORIZED (ML BATCH)
    if mode == "vectorized":
        import pandas as pd
        df = data
        for col in GOOGLE_ID_COLUMNS:
            if col in df.columns:
                # List comprehension preserves Python None (apply may convert None to NaN)
                values = [convert_google_id_value(v) for v in df[col]]
                df[col] = pd.Series(values, index=df.index, dtype=object)
        return df

    # 2. SCALAR (API SINGLE RECORD)
    record = data.copy()
    for key in GOOGLE_ID_COLUMNS:
        if key in record:
            record[key] = convert_google_id_value(record[key])
    return record
