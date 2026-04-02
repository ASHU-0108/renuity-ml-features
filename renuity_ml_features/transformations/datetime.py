# renuity_ml_features/transformations/datetime.py
"""
Date/time features — submission hour (UTC→local), months since phone linked.
Pandas-only — called by pipeline/batch.py.
"""

import numpy as np
import pandas as pd

from ..constants import STATE_TZ


def _parse_timestamps_vectorized(ts_series: pd.Series):
    """
    Vectorized multi-format timestamp parser.
    Returns (parsed_series, has_time_mask).

    Format priority:
      1. DD-MM-YYYY             → date-only (has_time=False)
      2. Unix timestamp         → has_time=True
      3. Everything else        → pd.to_datetime() generic (ISO8601 etc.)
         YYYY-MM-DD bare        → has_time=False
    """
    ts_str = ts_series.astype(str).str.strip()
    ts_str = ts_str.where(
        ~ts_str.str.lower().isin(["nan", "none", "null", "nat", ""]),
        other=np.nan,
    )

    # DD-MM-YYYY
    m_ddmmyyyy  = ts_str.str.match(r"^\d{2}-\d{2}-\d{4}$", na=False)
    parsed_ddmm = pd.to_datetime(
        ts_str.where(m_ddmmyyyy), format="%d-%m-%Y", errors="coerce"
    )

    # Unix timestamps (9-13 digits)
    m_unix     = ts_str.str.match(r"^\d{9,13}(\.\d+)?$", na=False) & ~m_ddmmyyyy
    unix_vals  = pd.to_numeric(ts_str.where(m_unix), errors="coerce")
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

    # First match wins
    parsed = parsed_ddmm.fillna(parsed_unix).fillna(parsed_generic)

    # has_time = False for date-only formats and unparseable
    m_yyyymmdd = ts_str.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    m_mmddyyyy = ts_str.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$", na=False)
    has_time   = parsed.notna() & ~m_ddmmyyyy & ~m_yyyymmdd & ~m_mmddyyyy

    return parsed, has_time


def compute_submission_hour(
    submission_timestamp: pd.Series,
    state: pd.Series,
) -> pd.Series:
    """
    Convert submission_timestamp to the lead's local hour in their state timezone.

    Date-only timestamps → -1
    Unknown/missing state → NaN
    Unparseable timestamp → NaN

    Returns pd.Series[Int64]
    """
    ts_parsed, has_time = _parse_timestamps_vectorized(submission_timestamp)
    ts_utc = ts_parsed.dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")
    state_tz = state.astype(str).str.strip().str.upper().map(STATE_TZ)

    hour = pd.Series(np.nan, index=submission_timestamp.index)
    hour[~has_time & ts_parsed.notna()] = -1

    for tz in state_tz.dropna().unique():
        mask = has_time & (state_tz == tz) & ts_utc.notna()
        if mask.any():
            hour[mask] = ts_utc[mask].dt.tz_convert(tz).dt.hour

    return hour.astype("Int64")


def compute_months_since_linked(
    link_date_series: pd.Series,
    submission_timestamp: pd.Series,
) -> pd.Series:
    """
    Decimal months between phone link date and submission timestamp.
    Negative values (phone linked after submission) → NaN.

    Returns pd.Series[float]
    """
    ts_parsed, _ = _parse_timestamps_vectorized(submission_timestamp)
    sub_ts = ts_parsed.dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")

    phone_start = pd.to_datetime(
        link_date_series,
        format="%a %b %d %Y %H:%M:%S GMT%z",
        errors="coerce",
        utc=True,
    )

    diff_months = (sub_ts - phone_start).dt.total_seconds() / (30.44 * 24 * 3600)
    diff_months = diff_months.where(diff_months >= 0, other=np.nan)
    return diff_months.round(2)
