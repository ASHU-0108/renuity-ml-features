# renuity_ml_features/transformations/geo.py
"""
Geospatial features — ZIP centroid enrichment, haversine distance,
coordinate-based timezone match.
Handles BOTH scalar (API) and vectorized (ML pandas) inputs.

enrich_zip_centroids is ML-batch only (no scalar path needed —
the API always has coordinates from the TrustedForm/ZIP lookup service).
"""

import logging
from math import atan2, cos, radians, sin, sqrt

from ..constants import US_TIMEZONES
from ._utils import _check_mode, _is_missing

logger = logging.getLogger(__name__)

# Module-level singletons — lazy init to avoid startup cost on import
_TF   = None
_NOMI = None


def _get_timezone_finder():
    global _TF
    if _TF is None:
        from timezonefinder import TimezoneFinder
        _TF = TimezoneFinder()
    return _TF


def _get_nominatim():
    global _NOMI
    if _NOMI is None:
        import pgeocode
        _NOMI = pgeocode.Nominatim("us")
    return _NOMI


# ============================================================
# PUBLIC API
# ============================================================

def enrich_zip_centroids(df, debug=False):
    """
    ML BATCH ONLY — Fill missing zip_codescom_lookup_latitude/longitude
    using pgeocode for all unique ZIP codes at once (vectorized).

    This pre-step runs before any distance or timezone features.
    The API team always has coordinates from their lookup service.

    Args:
        df:    pandas DataFrame (must contain 'zip', 'zip_codescom_lookup_latitude',
               'zip_codescom_lookup_longitude' columns)
        debug: print diagnostics

    Returns:
        df with missing centroids filled in-place
    """
    import pandas as pd

    lat_col = "zip_codescom_lookup_latitude"
    lon_col = "zip_codescom_lookup_longitude"

    missing_mask = (
        df[lat_col].isna()
        & df["zip"].notna()
        & (df["zip"].astype(str).str.strip() != "00000")
    )

    if debug:
        print(f"  ZIP centroid enrichment — missing: {missing_mask.sum()} / {len(df)}")

    if missing_mask.any():
        missing_zips = (
            df.loc[missing_mask, "zip"].astype(str).str.zfill(5).unique()
        )
        nomi    = _get_nominatim()
        results = nomi.query_postal_code(missing_zips.tolist())

        zip_lat_map = pd.Series(results["latitude"].values,  index=missing_zips)
        zip_lon_map = pd.Series(results["longitude"].values, index=missing_zips)

        fill_zips = df["zip"].astype(str).str.zfill(5)
        df.loc[missing_mask, lat_col] = fill_zips[missing_mask].map(zip_lat_map)
        df.loc[missing_mask, lon_col] = fill_zips[missing_mask].map(zip_lon_map)

    return df


def compute_distance_km(tf_lat, tf_lon, zip_lat, zip_lon, mode="auto"):
    """
    Haversine distance (km) between TrustedForm and ZIP centroid coordinates.
    Large distances indicate VPN usage, fake addresses, or bots.

    Args:
        tf_lat, tf_lon:   TrustedForm latitude/longitude  (scalar or pd.Series)
        zip_lat, zip_lon: ZIP centroid latitude/longitude (scalar or pd.Series)
        mode:             "auto", "scalar", or "vectorized"

    Returns:
        float | None (scalar) or pd.Series (vectorized)
    """
    is_series = _check_mode(tf_lat, mode, tf_lon, zip_lat, zip_lon)

    # 1. VECTORIZED (ML BATCH) — numpy for speed
    if mode == "vectorized" or (mode == "auto" and is_series):
        import numpy as np
        import pandas as pd

        lat1 = np.radians(pd.to_numeric(tf_lat,  errors="coerce"))
        lon1 = np.radians(pd.to_numeric(tf_lon,  errors="coerce"))
        lat2 = np.radians(pd.to_numeric(zip_lat, errors="coerce"))
        lon2 = np.radians(pd.to_numeric(zip_lon, errors="coerce"))

        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a    = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        # arctan2 is more numerically stable than arcsin near 0 and π
        dist = (6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))).round(4)

        any_null = tf_lat.isna() | tf_lon.isna() | zip_lat.isna() | zip_lon.isna()
        dist[any_null] = np.nan
        return pd.Series(dist, index=tf_lat.index)

    # 2. SCALAR (API SINGLE RECORD)
    vals = [tf_lat, tf_lon, zip_lat, zip_lon]
    if any(_is_missing(v) for v in vals):
        return None
    try:
        lat1, lon1, lat2, lon2 = (radians(float(v)) for v in vals)
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        return round(6371.0 * 2 * atan2(sqrt(a), sqrt(max(0.0, 1 - a))), 4)
    except Exception as e:
        logger.warning("compute_distance_km failed: %s", e)
        return None


def compute_timezone_match(tf_tz, zip_lat, zip_lon, mode="auto"):
    """
    Compare TrustedForm browser timezone vs ZIP centroid timezone.
    ZIP timezone is derived from coordinates using timezonefinder,
    which correctly handles multi-timezone states (TX, FL, KY, etc.).

    Args:
        tf_tz:           TrustedForm time_zone string   (scalar or pd.Series)
        zip_lat, zip_lon: ZIP centroid coordinates      (scalar or pd.Series)
        mode:            "auto", "scalar", or "vectorized"

    Returns (scalar): dict with keys:
        timezone_match     — 1=match / 0=mismatch / None=either side missing
        is_non_us_timezone — 1 if tf_tz is not a US timezone, else 0
        zip_timezone       — IANA timezone string derived from ZIP centroid

    Returns (vectorized): pd.DataFrame with those three columns.
        timezone_match uses NaN (not None) for missing.
    """
    is_series = _check_mode(tf_tz, mode, zip_lat, zip_lon)

    # 1. VECTORIZED (ML BATCH)
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        import numpy as np

        tf_finder = _get_timezone_finder()

        # Round to 1-degree grid (~111 km) to minimise unique timezonefinder calls.
        # TZ boundaries are much coarser than 111 km so this is safe.
        lat_r = zip_lat.round(0)
        lon_r = zip_lon.round(0)

        unique_pairs = (
            pd.DataFrame({"lat": lat_r, "lon": lon_r})
            .dropna()
            .drop_duplicates()
        )
        unique_pairs["tz"] = [
            tf_finder.timezone_at(lat=row.lat, lng=row.lon)
            for _, row in unique_pairs.iterrows()
        ]
        tz_map = {(row.lat, row.lon): row.tz for _, row in unique_pairs.iterrows()}

        zip_tz = pd.Series(
            [tz_map.get((la, lo)) if pd.notnull(la) else None for la, lo in zip(lat_r, lon_r)],
            index=zip_lat.index,
        )

        tf_tz_clean = tf_tz.astype(str).str.strip().where(tf_tz.notna())

        is_non_us = tf_tz_clean.map(
            lambda x: 0 if x is None else int(x not in US_TIMEZONES)
        )

        both_present = tf_tz_clean.notna() & zip_tz.notna()
        matches      = both_present & (is_non_us == 0) & (tf_tz_clean == zip_tz)

        tz_match = pd.Series(
            np.where(
                ~both_present, np.nan,
                np.where(is_non_us == 1, 0,
                np.where(matches, 1, 0)),
            ),
            index=zip_lat.index,
        )

        return pd.DataFrame({
            "timezone_match":     tz_match,
            "is_non_us_timezone": is_non_us,
            "zip_timezone":       zip_tz,
        }, index=zip_lat.index)

    # 2. SCALAR (API SINGLE RECORD)
    zip_tz = None
    if not _is_missing(zip_lat) and not _is_missing(zip_lon):
        try:
            tf_finder = _get_timezone_finder()
            zip_tz = tf_finder.timezone_at(lat=float(zip_lat), lng=float(zip_lon))
        except Exception as e:
            logger.warning("timezone_at lookup failed: %s", e)

    if _is_missing(tf_tz):
        is_non_us = None
        tz_match  = None
    else:
        is_non_us = int(tf_tz not in US_TIMEZONES)
        if zip_tz is None:
            tz_match = None
        elif is_non_us:
            tz_match = 0
        else:
            tz_match = 1 if tf_tz == zip_tz else 0

    return {
        "timezone_match":     tz_match,
        "is_non_us_timezone": is_non_us,
        "zip_timezone":       zip_tz,
    }
