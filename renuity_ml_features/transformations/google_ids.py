# renuity_ml_features/transformations/google_ids.py
"""
Google ID normalisation — convert float64 artefacts to clean strings.
Pandas-only — called by pipeline/batch.py.

The float issue arises when pandas reads integer IDs from CSV/parquet and
infers float64 due to NaN values: 123456.0 → "123456".
Non-numeric template strings like "{adgroupid}" are preserved as-is.
"""

import pandas as pd

from ._utils import _is_missing

GOOGLE_ID_COLUMNS = [
    "google_ad_group_id",
    "google_adwords_id",
    "google_creative_id",
    "google_form_id",
]


def convert_google_id_value(value) -> str | None:
    """
    Convert a single Google ID value from float/int to a clean string.
    Used by pipeline/record.py for the scalar API path.

    Rules:
      - None / NaN → None
      - Numeric     → str(int(float(value)))  e.g. 123456.0 → "123456"
      - Non-numeric → kept as-is              e.g. "{adgroupid}"
    """
    if _is_missing(value):
        return None
    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        s = str(value).strip()
        return s if s else None


def convert_google_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert Google ID columns from float64 artefacts to clean strings.
    Only modifies columns that are present in the DataFrame.
    """
    for col in GOOGLE_ID_COLUMNS:
        if col in df.columns:
            values = [convert_google_id_value(v) for v in df[col]]
            df[col] = pd.Series(values, index=df.index, dtype=object)
    return df
