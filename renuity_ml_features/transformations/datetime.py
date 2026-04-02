# renuity_ml_features/transformations/datetime.py
"""
Date/time features — submission hour (UTC→local), months since phone linked.
Handles BOTH scalar (API) and vectorized (ML pandas) inputs.

Timestamp formats supported (in priority order):
  1. DD-MM-YYYY          → date-only (submission_local_hour = -1)
  2. Unix timestamp      → seconds or milliseconds
  3. YYYY-MM-DD bare     → date-only
  4. MM/DD/YYYY bare     → date-only
  5. ISO8601 / generic   → full datetime
"""

import re
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from ..constants import STATE_TZ
from ._utils import _check_mode, _is_missing

logger = logging.getLogger(__name__)

# Pre-build ZoneInfo cache to avoid repeated lookups
_ZONE_CACHE = {tz: ZoneInfo(tz) for tz in set(STATE_TZ.values())}

# Patterns for date-only detection in scalar path
_RE_DDMMYYYY  = re.compile(r"^\d{2}-\d{2}-\d{4}$")
_RE_YYYYMMDD  = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RE_MMDDYYYY  = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")
_RE_UNIX      = re.compile(r"^\d{9,13}(\.\d+)?$")


# ============================================================
# INTERNAL HELPERS
# ============================================================

def _parse_timestamp_scalar(ts):
    """
    Parse a single timestamp value. Returns (datetime_utc_naive, has_time).

    has_time=False means the source had no time component → caller should
    treat the resulting hour as -1 rather than a real local hour.
    """
    if _is_missing(ts):
        return None, False

    s = str(ts).strip()
    if s.lower() in ("nan", "none", "null", "nat", ""):
        return None, False

    # 1. DD-MM-YYYY (must check before generic to avoid mis-parse)
    if _RE_DDMMYYYY.match(s):
        try:
            return datetime.strptime(s, "%d-%m-%Y"), False
        except ValueError:
            pass

    # 2. Unix timestamp (9-13 digits, optionally with decimals)
    if _RE_UNIX.match(s):
        try:
            val = float(s)
            ts_dt = datetime.fromtimestamp(
                val / 1000 if val > 1e11 else val,
                tz=timezone.utc,
            ).replace(tzinfo=None)
            return ts_dt, True
        except (OSError, OverflowError, ValueError):
            pass

    # 3. YYYY-MM-DD bare
    if _RE_YYYYMMDD.match(s):
        try:
            return datetime.strptime(s, "%Y-%m-%d"), False
        except ValueError:
            pass

    # 4. MM/DD/YYYY bare
    if _RE_MMDDYYYY.match(s):
        try:
            return datetime.strptime(s, "%m/%d/%Y"), False
        except ValueError:
            pass

    # 5. ISO8601 / generic — strip timezone info to normalize to UTC naive
    try:
        s_clean = re.sub(r"Z$", "+00:00", s)
        dt = datetime.fromisoformat(s_clean)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt, True
    except ValueError:
        pass

    # 6. Additional legacy formats
    for fmt in (
        "%m-%d-%Y %H:%M",
        "%a %b %d %Y %H:%M:%S GMT%z",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt, True
        except ValueError:
            continue

    return None, False


def _parse_timestamps_vectorized(ts_series):
    """
    Vectorized multi-format timestamp parser (ML batch only).
    Returns (parsed_series, has_time_mask).

    Runs one pd.to_datetime() call per format and combines with fillna().
    has_time=False for: DD-MM-YYYY, YYYY-MM-DD bare, MM/DD/YYYY bare, unparseable.
    """
    import pandas as pd
    import numpy as np

    ts_str = ts_series.astype(str).str.strip()
    ts_str = ts_str.where(
        ~ts_str.str.lower().isin(["nan", "none", "null", "nat", ""]),
        other=np.nan,
    )

    # DD-MM-YYYY
    m_ddmmyyyy = ts_str.str.match(r"^\d{2}-\d{2}-\d{4}$", na=False)
    parsed_ddmm = pd.to_datetime(
        ts_str.where(m_ddmmyyyy), format="%d-%m-%Y", errors="coerce"
    )

    # Unix timestamps (9-13 digits)
    m_unix = ts_str.str.match(r"^\d{9,13}(\.\d+)?$", na=False) & ~m_ddmmyyyy
    unix_vals = pd.to_numeric(ts_str.where(m_unix), errors="coerce")
    parsed_unix_s  = pd.to_datetime(unix_vals.where(unix_vals <= 1e11), unit="s",  errors="coerce", utc=False)
    parsed_unix_ms = pd.to_datetime(unix_vals.where(unix_vals >  1e11), unit="ms", errors="coerce", utc=False)
    parsed_unix    = parsed_unix_s.fillna(parsed_unix_ms)

    # Everything else — generic vectorized parse (ISO8601 etc.)
    ts_generic = (
        ts_str.where(~m_ddmmyyyy & ~m_unix)
              .str.replace(r"Z$", "+00:00", regex=True)
    )
    parsed_generic = pd.to_datetime(ts_generic, errors="coerce", utc=False)
    if hasattr(parsed_generic.dt, "tz") and parsed_generic.dt.tz is not None:
        parsed_generic = parsed_generic.dt.tz_localize(None)

    # First match wins — DD-MM-YYYY → Unix → generic
    parsed = parsed_ddmm.fillna(parsed_unix).fillna(parsed_generic)

    # has_time = False for date-only formats and unparseable
    m_yyyymmdd = ts_str.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    m_mmddyyyy = ts_str.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$", na=False)
    has_time   = parsed.notna() & ~m_ddmmyyyy & ~m_yyyymmdd & ~m_mmddyyyy

    return parsed, has_time


# ============================================================
# PUBLIC API
# ============================================================

def compute_submission_hour(submission_timestamp, state, mode="auto"):
    """
    Convert submission timestamp to the lead's local hour in their state timezone.

    Date-only timestamps → -1  (no time component, explicit unknown)
    Unknown/missing state  → NaN
    Unparseable timestamp  → NaN

    Args:
        submission_timestamp: str | None (scalar) or pd.Series (vectorized)
        state:                str | None (scalar) or pd.Series (vectorized)
        mode:                 "auto", "scalar", or "vectorized"

    Returns:
        int | None (scalar) or pd.Series[Int64] (vectorized)
    """
    is_series = _check_mode(submission_timestamp, mode, state)

    # 1. VECTORIZED (ML BATCH)
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        import numpy as np

        ts_parsed, has_time = _parse_timestamps_vectorized(submission_timestamp)
        ts_utc = ts_parsed.dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")
        state_tz = state.astype(str).str.strip().str.upper().map(STATE_TZ)

        hour = pd.Series(np.nan, index=submission_timestamp.index)
        # Date-only rows → -1
        hour[~has_time & ts_parsed.notna()] = -1

        # Per-timezone slice conversion — no per-row loop
        for tz in state_tz.dropna().unique():
            mask = has_time & (state_tz == tz) & ts_utc.notna()
            if mask.any():
                hour[mask] = ts_utc[mask].dt.tz_convert(tz).dt.hour

        return hour.astype("Int64")

    # 2. SCALAR (API SINGLE RECORD)
    if _is_missing(submission_timestamp) or _is_missing(state):
        return None

    dt, has_time = _parse_timestamp_scalar(submission_timestamp)
    if dt is None:
        return None
    if not has_time:
        return -1

    tz_name = STATE_TZ.get(str(state).strip().upper())
    if not tz_name:
        return None

    dt_utc = dt.replace(tzinfo=timezone.utc)
    return dt_utc.astimezone(_ZONE_CACHE.get(tz_name, ZoneInfo(tz_name))).hour


def compute_months_since_linked(link_date_str, submission_timestamp, mode="auto"):
    """
    Decimal months between phone link date and submission timestamp.
    Anchored to submission_timestamp for reproducibility.

    Negative values (phone linked after submission) → None / NaN (bad data).

    Args:
        link_date_str:        str | None (scalar) or pd.Series (vectorized)
        submission_timestamp: str | None (scalar) or pd.Series (vectorized)
        mode:                 "auto", "scalar", or "vectorized"

    Returns:
        float | None (scalar) or pd.Series[float] (vectorized)
    """
    is_series = _check_mode(link_date_str, mode, submission_timestamp)

    # 1. VECTORIZED (ML BATCH)
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        import numpy as np

        ts_parsed, _ = _parse_timestamps_vectorized(submission_timestamp)
        sub_ts = ts_parsed.dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")

        phone_start = pd.to_datetime(
            link_date_str,
            format="%a %b %d %Y %H:%M:%S GMT%z",
            errors="coerce",
            utc=True,
        )

        # 30.44 = average days per month (accounts for leap years)
        diff_months = (sub_ts - phone_start).dt.total_seconds() / (30.44 * 24 * 3600)
        diff_months = diff_months.where(diff_months >= 0, other=np.nan)
        return diff_months.round(2)

    # 2. SCALAR (API SINGLE RECORD)
    if _is_missing(link_date_str) or _is_missing(submission_timestamp):
        return None

    sub_dt, _ = _parse_timestamp_scalar(submission_timestamp)
    if sub_dt is None:
        return None

    # Phone start date: JS-style format e.g. "Mon Jan 03 2025 18:43:22 GMT+0000"
    phone_dt = None
    for fmt in ("%a %b %d %Y %H:%M:%S GMT%z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d"):
        try:
            phone_dt = datetime.strptime(str(link_date_str).strip(), fmt)
            if phone_dt.tzinfo is not None:
                phone_dt = phone_dt.astimezone(timezone.utc).replace(tzinfo=None)
            break
        except ValueError:
            continue

    if phone_dt is None:
        return None

    diff_months = (sub_dt - phone_dt).total_seconds() / (30.44 * 24 * 3600)
    return round(diff_months, 2) if diff_months >= 0 else None
