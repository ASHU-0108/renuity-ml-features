# renuity_ml_features/transformations/geo.py
"""
Geospatial features — ZIP centroid enrichment, haversine distance,
coordinate-based timezone match.
Pandas-only — called by pipeline/batch.py.
"""

import numpy as np
import pandas as pd

from ..constants import US_TIMEZONES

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


def enrich_zip_centroids(df: pd.DataFrame, debug: bool = False) -> pd.DataFrame:
    """
    Fill missing zip_codescom_lookup_latitude/longitude using pgeocode.
    Batch-queries all unique missing ZIPs at once — no per-row loop.
    """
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
        missing_zips = df.loc[missing_mask, "zip"].astype(str).str.zfill(5).unique()
        nomi    = _get_nominatim()
        results = nomi.query_postal_code(missing_zips.tolist())

        zip_lat_map = pd.Series(results["latitude"].values,  index=missing_zips)
        zip_lon_map = pd.Series(results["longitude"].values, index=missing_zips)

        fill_zips = df["zip"].astype(str).str.zfill(5)
        df.loc[missing_mask, lat_col] = fill_zips[missing_mask].map(zip_lat_map)
        df.loc[missing_mask, lon_col] = fill_zips[missing_mask].map(zip_lon_map)

    return df


def compute_distance_km(
    tf_lat: pd.Series,
    tf_lon: pd.Series,
    zip_lat: pd.Series,
    zip_lon: pd.Series,
) -> pd.Series:
    """
    Haversine distance (km) between TrustedForm and ZIP centroid coordinates.
    Fully vectorized with numpy.
    """
    lat1 = np.radians(pd.to_numeric(tf_lat,  errors="coerce"))
    lon1 = np.radians(pd.to_numeric(tf_lon,  errors="coerce"))
    lat2 = np.radians(pd.to_numeric(zip_lat, errors="coerce"))
    lon2 = np.radians(pd.to_numeric(zip_lon, errors="coerce"))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a    = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist = (6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))).round(4)

    any_null = tf_lat.isna() | tf_lon.isna() | zip_lat.isna() | zip_lon.isna()
    dist[any_null] = np.nan
    return pd.Series(dist, index=tf_lat.index)


def compute_timezone_match(
    tf_tz: pd.Series,
    zip_lat: pd.Series,
    zip_lon: pd.Series,
) -> pd.DataFrame:
    """
    Compare TrustedForm browser timezone vs ZIP centroid timezone.
    Rounds coordinates to 1-degree grid to minimise unique timezonefinder calls.

    Returns pd.DataFrame with columns:
        timezone_match, is_non_us_timezone, zip_timezone
    """
    tf_finder = _get_timezone_finder()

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
