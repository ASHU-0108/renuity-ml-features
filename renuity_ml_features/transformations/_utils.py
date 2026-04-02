# transformations/_utils.py
"""Shared utility helpers — no pandas dependency."""

import math
from typing import Any


def _is_missing(val: Any) -> bool:
    """Check if value is None, NaN, or string 'nan'."""
    if val is None:
        return True
    try:
        if isinstance(val, float) and math.isnan(val):
            return True
    except (TypeError, ValueError):
        pass
    if str(val).strip().lower() == "nan":
        return True
    return False
