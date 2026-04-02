# transformations/_utils.py
"""Shared validation and utility helpers — no pandas dependency."""

import math
from typing import Any


def _is_pandas_series(obj: Any) -> bool:
    """
    Checks if an object is a Pandas Series WITHOUT importing pandas.
    This prevents massive memory/latency overhead for the API team.
    """
    return obj.__class__.__name__ == 'Series' and 'pandas' in obj.__class__.__module__


def _check_mode(primary_data: Any, mode: str, *secondary_data: Any) -> bool:
    """
    Validate inputs and determine execution mode.

    Returns True if primary_data is a pandas Series, False otherwise.
    Raises TypeError on mode/input mismatches.
    """
    is_series = _is_pandas_series(primary_data)

    for data in secondary_data:
        if data is not None and _is_pandas_series(data) != is_series:
            raise TypeError("All inputs must be scalar or all must be pd.Series")

    if mode == "scalar" and is_series:
        raise TypeError("mode='scalar' but received pd.Series")
    if mode == "vectorized" and not is_series:
        raise TypeError("mode='vectorized' but received scalar input")

    return is_series


def _is_missing(val: Any) -> bool:
    """Check if value is None or NaN without requiring pandas."""
    if val is None:
        return True
    try:
        if isinstance(val, float) and math.isnan(val):
            return True
    except (TypeError, ValueError):
        pass
    if str(val).strip().lower() == 'nan':
        return True
    return False
