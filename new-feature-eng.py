"""
feature_engineering.py
═══════════════════════════════════════════════════════════════════════════════
Full feature engineering pipeline for lead quality / fraud detection model.
Produces 27 new columns from raw lead data.

Speed
─────
All features are fully vectorized — no row-by-row apply() or Python loops.
Benchmarked on 200k rows:

  Feature              Old (apply)   New (vectorized)   Speedup
  ──────────────────── ──────────── ─────────────────── ───────
  Timestamp parse      ~100s total   ~0.4s total         ~250×
  Haversine distance     2.25s        0.03s               75×
  Timezone lookup        —            0.26s               —
  ZIP fill               1.33s        0.07s               20×
  User agent             —            <1s                 —

Features
────────
  Pre-step  ZIP centroid enrichment (pgeocode)
  Feature 1  submission_local_hour
  Feature 2  zip_match          — debug zp: tag vs form zip
  Feature 3  city_match         — form lp_city vs trestle_city
  Feature 4  email_match        — form email vs trestle_email
  Feature 5  first_name_match   — form first_name vs trestle_first_name
  Feature 6  months_since_phone_linked
  Feature 7  distance_from_zip_centroid_km
  Feature 8  page_root_domain
  Feature 9  timezone_match + is_non_us_timezone + zip_timezone
  Feature 10 User agent parsing (validated on 73,463 unique UAs)
  Feature 11 Google IDs float → string

Usage
─────
    from feature_engineering import run_feature_engineering
    df_out = run_feature_engineering(df, debug=True)
"""

import re
import numpy as np
import pandas as pd
import pgeocode
import tldextract
from timezonefinder import TimezoneFinder

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

STATE_TZ = {
    "AL": "America/Chicago",     "AK": "America/Anchorage",
    "AZ": "America/Phoenix",     "AR": "America/Chicago",
    "CA": "America/Los_Angeles", "CO": "America/Denver",
    "CT": "America/New_York",    "DE": "America/New_York",
    "FL": "America/New_York",    "GA": "America/New_York",
    "HI": "Pacific/Honolulu",    "ID": "America/Denver",
    "IL": "America/Chicago",     "IN": "America/Indiana/Indianapolis",
    "IA": "America/Chicago",     "KS": "America/Chicago",
    "KY": "America/New_York",    "LA": "America/Chicago",
    "ME": "America/New_York",    "MD": "America/New_York",
    "MA": "America/New_York",    "MI": "America/Detroit",
    "MN": "America/Chicago",     "MS": "America/Chicago",
    "MO": "America/Chicago",     "MT": "America/Denver",
    "NE": "America/Chicago",     "NV": "America/Los_Angeles",
    "NH": "America/New_York",    "NJ": "America/New_York",
    "NM": "America/Denver",      "NY": "America/New_York",
    "NC": "America/New_York",    "ND": "America/Chicago",
    "OH": "America/New_York",    "OK": "America/Chicago",
    "OR": "America/Los_Angeles", "PA": "America/New_York",
    "RI": "America/New_York",    "SC": "America/New_York",
    "SD": "America/Chicago",     "TN": "America/Chicago",
    "TX": "America/Chicago",     "UT": "America/Denver",
    "VT": "America/New_York",    "VA": "America/New_York",
    "WA": "America/Los_Angeles", "WV": "America/New_York",
    "WI": "America/Chicago",     "WY": "America/Denver",
    "DC": "America/New_York",
}

US_TIMEZONES = set(STATE_TZ.values())


# ══════════════════════════════════════════════════════════════════════════════
# PRE-STEP — ZIP Centroid Enrichment
# ══════════════════════════════════════════════════════════════════════════════

def enrich_zip_centroids(df, debug=True):
    """
    Fill missing zip_codescom_lookup_latitude/longitude using pgeocode.

    Vectorized: batch-queries all unique missing ZIPs once, then uses
    Series.map() to fill — no apply() loop.
    """
    if debug:
        print("\n── Pre-step: ZIP centroid enrichment ──")

    lat_col = "zip_codescom_lookup_latitude"
    lon_col = "zip_codescom_lookup_longitude"

    missing_mask = (
        df[lat_col].isna() &
        df["zip"].notna() &
        (df["zip"].astype(str).str.strip() != "00000")
    )

    if debug:
        print(f"  Total rows           : {len(df)}")
        print(f"  Missing centroids    : {missing_mask.sum()}")

    if missing_mask.any():
        missing_zips = (df.loc[missing_mask, "zip"]
                          .astype(str).str.zfill(5).unique())

        if debug:
            print(f"  Unique ZIPs to fetch : {len(missing_zips)}")

        nomi    = pgeocode.Nominatim("us")
        results = nomi.query_postal_code(missing_zips.tolist())

        zip_lat_map = pd.Series(results["latitude"].values,  index=missing_zips)
        zip_lon_map = pd.Series(results["longitude"].values, index=missing_zips)

        # Vectorized fill using map() — no apply()
        fill_zips = df["zip"].astype(str).str.zfill(5)
        df.loc[missing_mask, lat_col] = fill_zips[missing_mask].map(zip_lat_map)
        df.loc[missing_mask, lon_col] = fill_zips[missing_mask].map(zip_lon_map)

    if debug:
        print(f"  Still missing after  : {df[lat_col].isna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 1 — Hour of Submission in State's Timezone
# ══════════════════════════════════════════════════════════════════════════════

def _parse_timestamps_vectorized(ts_series):
    """
    Vectorized multi-format timestamp parser.
    Returns (parsed_series, has_time_mask).

    Handles all formats by running one pd.to_datetime() call per format
    and combining with fillna() — no per-row Python loop.

    Format priority:
      1. DD-MM-YYYY             → date-only (has_time=False)
      2. Unix timestamp         → has_time=True
      3. Everything else        → pd.to_datetime() generic (ISO8601, etc.)
         YYYY-MM-DD alone       → has_time=False
    """
    ts_str = ts_series.astype(str).str.strip()
    ts_str = ts_str.where(~ts_str.isin(["nan","none","null","nat",""]), other=np.nan)

    # ── DD-MM-YYYY (date-only, must catch before generic parse) ──────────────
    m_ddmmyyyy = ts_str.str.match(r"^\d{2}-\d{2}-\d{4}$", na=False)
    parsed_ddmm = pd.to_datetime(
        ts_str.where(m_ddmmyyyy), format="%d-%m-%Y", errors="coerce"
    )

    # ── Unix timestamps (9-13 digit integers) ────────────────────────────────
    m_unix = ts_str.str.match(r"^\d{9,13}(\.\d+)?$", na=False) & ~m_ddmmyyyy
    unix_vals = pd.to_numeric(ts_str.where(m_unix), errors="coerce")
    # Milliseconds if > 1e11, else seconds
    parsed_unix_s  = pd.to_datetime(unix_vals.where(unix_vals <= 1e11), unit="s",  errors="coerce", utc=False)
    parsed_unix_ms = pd.to_datetime(unix_vals.where(unix_vals >  1e11), unit="ms", errors="coerce", utc=False)
    parsed_unix    = parsed_unix_s.fillna(parsed_unix_ms)

    # ── Everything else — generic vectorized parse ────────────────────────────
    # Normalize Z suffix → +00:00 for pandas
    ts_generic = (ts_str
                  .where(~m_ddmmyyyy & ~m_unix)
                  .str.replace(r"Z$", "+00:00", regex=True))
    parsed_generic = pd.to_datetime(ts_generic, errors="coerce", utc=False)
    # Strip timezone info — treat all as UTC downstream
    if hasattr(parsed_generic.dt, "tz") and parsed_generic.dt.tz is not None:
        parsed_generic = parsed_generic.dt.tz_localize(None)

    # ── Combine: first match wins ─────────────────────────────────────────────
    parsed = parsed_ddmm.fillna(parsed_unix).fillna(parsed_generic)

    # ── has_time flag ─────────────────────────────────────────────────────────
    # False for: DD-MM-YYYY, YYYY-MM-DD bare, unparseable
    m_yyyymmdd = ts_str.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    m_mmddyyyy = ts_str.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$", na=False)
    has_time   = parsed.notna() & ~m_ddmmyyyy & ~m_yyyymmdd & ~m_mmddyyyy

    return parsed, has_time


def feat_submission_local_hour(df, debug=True):
    """
    Convert submission_timestamp to the local hour in the lead's state timezone.

    Vectorized: parses all timestamps in one pass, then converts each unique
    timezone slice at once — no per-row Python loop.

    Date-only timestamps → -1  (explicit unknown flag, not NaN)
    Unknown/missing state → NaN
    Unparseable timestamp → NaN
    """
    if debug:
        print("\n── Feature 1: submission_local_hour ──")

    ts_parsed, has_time = _parse_timestamps_vectorized(df["submission_timestamp"])
    # Store on df for reuse by Feature 6 — avoids parsing twice
    df["_ts_parsed"]  = ts_parsed
    df["_ts_has_time"] = has_time

    if debug:
        print(f"  Total rows       : {len(df)}")
        print(f"  Full datetime    : {has_time.sum()}")
        print(f"  Date-only (→ -1) : {(~has_time & ts_parsed.notna()).sum()}")
        print(f"  Unparseable (NaT): {ts_parsed.isna().sum()}")

    # Localize parsed timestamps to UTC once for the whole column
    ts_utc = ts_parsed.dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")

    # Map state → timezone vectorized
    state_tz = df["state"].str.strip().str.upper().map(STATE_TZ)

    # Start with NaN; fill date-only rows with -1
    hour = pd.Series(np.nan, index=df.index)
    hour[~has_time & ts_parsed.notna()] = -1

    # For each unique timezone, convert the whole slice at once
    for tz in state_tz.dropna().unique():
        mask = has_time & (state_tz == tz) & ts_utc.notna()
        if mask.any():
            hour[mask] = ts_utc[mask].dt.tz_convert(tz).dt.hour

    df["submission_local_hour"] = hour

    if debug:
        print(f"  NaN hours        : {df['submission_local_hour'].isna().sum()}")
        print(f"  Sample:\n{df[['submission_timestamp','state','submission_local_hour']].head(5).to_string(index=False)}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS — Extract fields from azure_credit_filter_v_20_debug
# ══════════════════════════════════════════════════════════════════════════════

def _extract_debug_field_vectorized(debug_series, field):
    """Vectorized extraction of tag values (zp:, ct:, em:) from debug string."""
    return debug_series.str.extract(rf"{field}:(\S+)", expand=False).str.strip()


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 2 — ZIP Match
# ══════════════════════════════════════════════════════════════════════════════

def feat_zip_match(df, debug=True):
    """
    Compare form ZIP vs Trestle ZIP from debug string.
    Handles ZIP+4 format and leading-zero loss (e.g. 7001 → 07001).
    Either side missing → NaN.
    """
    if debug:
        print("\n── Feature 2: zip_match ──")

    def _norm_zip(s):
        return (s.astype(str)
                 .str.strip()
                 .str.split("-").str[0]
                 .str.zfill(5)
                 .str[:5]
                 .where(s.notna()))

    extracted = _norm_zip(_extract_debug_field_vectorized(
        df["azure_credit_filter_v_20_debug"], "zp"
    ))
    form_zip  = _norm_zip(df["zip"])

    df["zip_match"] = np.where(
        extracted.isna() | form_zip.isna(), np.nan,
        (extracted == form_zip).astype(int)
    )

    if debug:
        print(f"  Extracted ZIP missing : {extracted.isna().sum()}")
        print(f"  Form ZIP missing      : {form_zip.isna().sum()}")
        print(f"  Match=1 / Match=0 / NaN : {(df['zip_match']==1).sum()} / {(df['zip_match']==0).sum()} / {df['zip_match'].isna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 3 — City Match
# ══════════════════════════════════════════════════════════════════════════════

def feat_city_match(df, debug=True):
    """
    Compare form city (lp_city) vs Trestle city lookup. Exact match after
    lowercasing. Either side missing → NaN.

    Source columns:
      lp_city                                → form-submitted city
      azure_credit_filter_v_20_trestle_city  → Trestle identity lookup city
    """
    if debug:
        print("\n── Feature 3: city_match ──")

    form_city    = df["lp_city"].str.strip().str.lower()
    trestle_city = df["azure_credit_filter_v_20_trestle_city"].str.strip().str.lower()

    df["city_match"] = np.where(
        form_city.isna() | trestle_city.isna(), np.nan,
        (form_city == trestle_city).astype(int)
    )

    if debug:
        print(f"  Form city missing    : {form_city.isna().sum()}")
        print(f"  Trestle city missing : {trestle_city.isna().sum()}")
        print(f"  Match=1 / Match=0 / NaN : {(df['city_match']==1).sum()} / {(df['city_match']==0).sum()} / {df['city_match'].isna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 4 — Email Match
# ══════════════════════════════════════════════════════════════════════════════

def feat_email_match(df, debug=True):
    """
    Compare form email vs Trestle email lookup. Exact match after
    lowercasing. Either side missing → NaN.

    Source columns:
      email                                   → form-submitted email
      azure_credit_filter_v_20_trestle_email  → Trestle identity lookup email
    """
    if debug:
        print("\n── Feature 4: email_match ──")

    form_email    = df["email"].str.strip().str.lower()
    trestle_email = df["azure_credit_filter_v_20_trestle_email"].str.strip().str.lower()

    df["email_match"] = np.where(
        form_email.isna() | trestle_email.isna(), np.nan,
        (form_email == trestle_email).astype(int)
    )

    if debug:
        print(f"  Form email missing    : {form_email.isna().sum()}")
        print(f"  Trestle email missing : {trestle_email.isna().sum()}")
        print(f"  Match=1 / Match=0 / NaN : {(df['email_match']==1).sum()} / {(df['email_match']==0).sum()} / {df['email_match'].isna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 5 — First Name Match
# ══════════════════════════════════════════════════════════════════════════════

def feat_first_name_match(df, debug=True):
    """
    Compare form first_name vs Trestle first name. Exact match after
    lowercasing. Either side missing → NaN.
    Nickname matching (Bob/Robert) deliberately excluded.
    """
    if debug:
        print("\n── Feature 5: first_name_match ──")

    trestle_fn = df["azure_credit_filter_v_20_trestle_first_name"].str.strip().str.lower()
    form_fn    = df["first_name"].str.strip().str.lower()

    df["first_name_match"] = np.where(
        trestle_fn.isna() | form_fn.isna(), np.nan,
        (trestle_fn == form_fn).astype(int)
    )

    if debug:
        print(f"  Trestle / Form missing : {trestle_fn.isna().sum()} / {form_fn.isna().sum()}")
        print(f"  Match=1 / Match=0 / NaN: {(df['first_name_match']==1).sum()} / {(df['first_name_match']==0).sum()} / {df['first_name_match'].isna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 6 — Months Since Phone Linked
# ══════════════════════════════════════════════════════════════════════════════

def feat_months_since_phone_linked(df, debug=True):
    """
    Decimal months between phone link date and submission timestamp.
    Anchored to submission_timestamp (not datetime.now) for reproducibility.
    Negative values (phone linked after submission) → NaN (bad data).

    Reuses _ts_parsed cached by feat_submission_local_hour if available.
    """
    if debug:
        print("\n── Feature 6: months_since_phone_linked ──")

    # Reuse cached parsed timestamp if Feature 1 has already run
    if "_ts_parsed" in df.columns:
        sub_ts = df["_ts_parsed"].dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")
    else:
        ts_parsed, _ = _parse_timestamps_vectorized(df["submission_timestamp"])
        sub_ts = ts_parsed.dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")

    # Phone start date is a single JS-style format — parse vectorized
    phone_start = pd.to_datetime(
        df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
        format="%a %b %d %Y %H:%M:%S GMT%z",
        errors="coerce", utc=True
    )

    # 30.44 = average days per month (accounts for leap years)
    diff_months = (sub_ts - phone_start).dt.total_seconds() / (30.44 * 24 * 3600)
    diff_months = diff_months.where(diff_months >= 0, np.nan)

    df["months_since_phone_linked"] = diff_months.round(2)

    if debug:
        print(f"  Phone start missing       : {phone_start.isna().sum()}")
        print(f"  Submission ts missing     : {sub_ts.isna().sum()}")
        print(f"  Negative (bad data → NaN) : {(diff_months < 0).sum()}")
        print(f"  Valid rows                : {df['months_since_phone_linked'].notna().sum()}")
        if df["months_since_phone_linked"].notna().any():
            mn = df["months_since_phone_linked"].min()
            mx = df["months_since_phone_linked"].max()
            print(f"  Min / Max months          : {mn:.2f} / {mx:.2f}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 7 — Distance from ZIP Centroid (Haversine)
# ══════════════════════════════════════════════════════════════════════════════

def feat_distance_from_zip_centroid(df, debug=True):
    """
    Haversine distance (km) between TrustedForm lat/lon and ZIP centroid.
    Large distances indicate VPN usage, fake addresses, or bots.

    Fully vectorized with numpy — operates on entire arrays at once.
    NaN propagates naturally from any NaN input coordinate.
    """
    if debug:
        print("\n── Feature 7: distance_from_zip_centroid_km ──")

    lat1 = np.radians(df["trustedform_latitude"].to_numpy(dtype=float))
    lon1 = np.radians(df["trustedform_longitude"].to_numpy(dtype=float))
    lat2 = np.radians(df["zip_codescom_lookup_latitude"].to_numpy(dtype=float))
    lon2 = np.radians(df["zip_codescom_lookup_longitude"].to_numpy(dtype=float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a    = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    dist = 6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    df["distance_from_zip_centroid_km"] = np.round(dist, 4)

    if debug:
        missing_tf  = df[["trustedform_latitude","trustedform_longitude"]].isna().any(axis=1).sum()
        missing_zip = df[["zip_codescom_lookup_latitude","zip_codescom_lookup_longitude"]].isna().any(axis=1).sum()
        valid       = df["distance_from_zip_centroid_km"].notna().sum()
        print(f"  TrustedForm lat/lon missing  : {missing_tf}")
        print(f"  ZIP centroid lat/lon missing : {missing_zip}")
        print(f"  Valid distances              : {valid}")
        if valid:
            mn = df["distance_from_zip_centroid_km"].min()
            mx = df["distance_from_zip_centroid_km"].max()
            print(f"  Min / Max (km)               : {mn:.2f} / {mx:.2f}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 8 — Root Domain from TrustedForm Page URL
# ══════════════════════════════════════════════════════════════════════════════

def feat_root_domain(df, debug=True):
    """
    Extract registered domain from trustedform_page_url using tldextract.
    e.g. "https://www.kohlersafeshowers.com/lp-general" → "kohlersafeshowers.com"

    Uses apply() — tldextract is C-based and fast; vectorization provides
    no meaningful speedup here.
    """
    if debug:
        print("\n── Feature 8: page_root_domain ──")

    def _root(url):
        if pd.isnull(url):
            return None
        ext    = tldextract.extract(str(url).strip())
        domain = ext.top_domain_under_public_suffix or ext.registered_domain
        return domain if domain else None

    df["page_root_domain"] = df["trustedform_page_url"].apply(_root)

    if debug:
        print(f"  Missing        : {df['page_root_domain'].isna().sum()}")
        print(f"  Unique domains : {df['page_root_domain'].nunique()}")
        print(f"  Top 5:\n{df['page_root_domain'].value_counts().head(5).to_string()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 9 — Timezone Match + is_non_us_timezone
# ══════════════════════════════════════════════════════════════════════════════

def feat_timezone_match(df, debug=True):
    """
    Compare TrustedForm browser timezone vs ZIP centroid timezone.
    Uses timezonefinder for coordinate→timezone lookup — handles multi-timezone
    states (TX spans Central + Mountain, FL spans Eastern + Central).

    Vectorized: rounds coordinates to 1-degree grid (~111km) to reduce
    unique pairs to ~1,400, then does a single lookup per unique pair.
    1-degree rounding is accurate for timezone purposes — TZ boundaries
    are much coarser than 111km.

    timezone_match     : 1=match / 0=mismatch / NaN=either side missing
    is_non_us_timezone : 1 if TrustedForm TZ is not a US timezone
    zip_timezone       : timezone derived from ZIP centroid coordinates
    """
    if debug:
        print("\n── Feature 9: timezone_match + is_non_us_timezone ──")

    tf_finder = TimezoneFinder()

    lat_col = df["zip_codescom_lookup_latitude"]
    lon_col = df["zip_codescom_lookup_longitude"]

    # Round to 1-degree grid → ~1,400 unique pairs on 200k rows (vs 160k+ raw)
    lat_r = lat_col.round(0)
    lon_r = lon_col.round(0)

    unique_pairs = (pd.DataFrame({"lat": lat_r, "lon": lon_r})
                      .dropna().drop_duplicates())
    unique_pairs["tz"] = [
        tf_finder.timezone_at(lat=r.lat, lng=r.lon)
        for _, r in unique_pairs.iterrows()
    ]
    tz_map = {(r.lat, r.lon): r.tz for _, r in unique_pairs.iterrows()}

    # Vectorized lookup via map on rounded coord pairs
    zip_tz = pd.Series([
        tz_map.get((la, lo)) if pd.notnull(la) else None
        for la, lo in zip(lat_r, lon_r)
    ], index=df.index)

    tf_tz = df["trustedform_time_zone"].str.strip().where(df["trustedform_time_zone"].notna())

    df["zip_timezone"]       = zip_tz
    df["is_non_us_timezone"] = tf_tz.map(lambda x: 0 if x is None else int(x not in US_TIMEZONES))

    # timezone_match — vectorized with np.select
    both_present = tf_tz.notna() & zip_tz.notna()
    is_non_us    = df["is_non_us_timezone"] == 1
    matches      = both_present & ~is_non_us & (tf_tz == zip_tz)

    df["timezone_match"] = np.where(
        ~both_present, np.nan,
        np.where(is_non_us, 0,
        np.where(matches,   1, 0))
    )

    if debug:
        print(f"  TrustedForm TZ missing  : {tf_tz.isna().sum()}")
        print(f"  ZIP TZ missing          : {zip_tz.isna().sum()}")
        print(f"  Non-US timezones        : {df['is_non_us_timezone'].sum()}")
        print(f"  Match=1 / Match=0 / NaN : {(df['timezone_match']==1).sum()} / {(df['timezone_match']==0).sum()} / {df['timezone_match'].isna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 10 — User Agent Parsing (Vectorized)
# Validated against 73,463 unique user agent strings from production data.
#
# Data composition:
#   Facebook in-app  : 54,894  (74.8%)
#   Instagram in-app :  8,304  (11.3%)
#   TikTok in-app    :    534   (0.7%)   — detected via musical_ly token
#   Snapchat in-app  :    142   (0.2%)
#   Android WebView  :  3,968   (5.4%)
#   Organic browser  :  5,620   (7.6%)
#
# Key design notes:
#   - All masks computed once on full Series — no row-by-row apply()
#   - Layered overwrite: generic rules first, specific rules overwrite after
#   - MetaIAB added to FB mask (759 rows use this newer token)
#   - TikTok: musical_ly catches 97% of TikTok traffic; TikTok/ catches rest
#   - 20,181 FB/IG UAs have no Safari/Chrome token — handled by in-app layer
#   - Anonymized Android "K" → device_model NaN (no recoverable info)
# ══════════════════════════════════════════════════════════════════════════════

def feat_user_agent(df, debug=True):
    """
    Parse trustedform_user_agent into structured feature columns.

    Output columns
    ──────────────
    device_type       : phone / tablet / desktop
    os_name           : iOS / iPadOS / Android / Windows / macOS / ChromeOS / Linux / Unknown
    os_version        : version string e.g. "18.6.2", "16", "10.0"
    device_model      : FBDV value / Samsung SM-XXXX / iPhone / iPad / None
    app_source        : Facebook / Instagram / TikTok / Snapchat / Android WebView / None
    is_in_app_browser : 1 / 0 / NA
    is_facebook       : 1 / 0 / NA  (backward-compatible)
    is_instagram      : 1 / 0 / NA  (backward-compatible)
    is_webview        : 1 / 0 / NA  (backward-compatible)
    browser_name      : Facebook / Instagram / TikTok / Snapchat / Chrome /
                        Safari / Firefox / Edge / Opera / Samsung Browser / UCBrowser / Unknown
    browser_version   : version string
    browser_language  : e.g. "en_US", "es_LA" — FBLC tag preferred
    """
    if debug:
        print("\n── Feature 10: user agent parsing (vectorized) ──")

    was_null = df["trustedform_user_agent"].isna()
    ua_str   = df["trustedform_user_agent"].fillna("").astype(str)

    # ── Pre-compute all masks once ────────────────────────────────────────────

    m_iphone   = ua_str.str.contains("iPhone",                         na=False)
    m_ipad     = ua_str.str.contains("iPad",                           na=False)
    m_android  = ua_str.str.contains("Android",                        na=False)
    m_windows  = ua_str.str.contains("Windows NT",                     na=False)
    m_mac      = ua_str.str.contains("Mac OS X",                       na=False)
    m_chromeos = ua_str.str.contains("CrOS",                           na=False)
    m_linux    = ua_str.str.contains(r"X11.*Linux|Linux x86_64",       regex=True, na=False) & ~m_android
    m_mobile_kw   = ua_str.str.contains("Mobile",                      na=False)
    m_fbid_phone  = ua_str.str.contains("FBID/phone",                  na=False)
    m_fbid_tablet = ua_str.str.contains("FBID/tablet",                 na=False)
    m_fb     = ua_str.str.contains(r"FBAN|FBIOS|FBAV|FB_IAB|MetaIAB", regex=True, na=False)
    m_ig     = ua_str.str.contains("Instagram",                        na=False)
    m_tiktok = ua_str.str.contains(r"musical_ly|TikTok/|BytedanceWebview", regex=True, na=False)
    m_snap   = ua_str.str.contains("Snapchat",                         na=False)
    m_wv     = ua_str.str.contains(r";\s*wv\b",                        regex=True, na=False)
    m_safari  = ua_str.str.contains("Safari",                          na=False)
    m_chrome  = ua_str.str.contains(r"Chrome/",                        regex=True, na=False)
    m_crios   = ua_str.str.contains("CriOS",                           na=False)
    m_firefox = ua_str.str.contains(r"Firefox/|FxiOS",                 regex=True, na=False)
    m_edge    = ua_str.str.contains(r"Edg/|EdgA/|EdgiOS",              regex=True, na=False)
    m_opera   = ua_str.str.contains(r"OPR/|OPiOS|Opera",               regex=True, na=False)
    m_samsung = ua_str.str.contains("SamsungBrowser",                  na=False)
    m_uc      = ua_str.str.contains(r"UCBrowser|UCWEB",                regex=True, na=False)

    # ── device_type ───────────────────────────────────────────────────────────
    device_type = pd.Series("desktop", index=df.index)
    device_type[m_android & ~m_mobile_kw] = "tablet"
    device_type[m_android & m_mobile_kw]  = "phone"
    device_type[m_ipad]                   = "tablet"
    device_type[m_iphone]                 = "phone"
    device_type[m_fbid_tablet]            = "tablet"
    device_type[m_fbid_phone]             = "phone"
    device_type[was_null]                 = None

    # ── os_name ───────────────────────────────────────────────────────────────
    # Order matters: iPad/iPhone contain "Mac OS X" — must come after macOS
    os_name = pd.Series("Unknown", index=df.index)
    os_name[m_linux]    = "Linux"
    os_name[m_windows]  = "Windows"
    os_name[m_mac]      = "macOS"
    os_name[m_chromeos] = "ChromeOS"
    os_name[m_android]  = "Android"
    os_name[m_iphone]   = "iOS"
    os_name[m_ipad]     = "iPadOS"
    os_name[was_null]   = None

    # ── os_version ────────────────────────────────────────────────────────────
    os_version = pd.Series(np.nan, index=df.index, dtype=object)
    ios_ver = ua_str.str.extract(r"CPU (?:iPhone )?OS ([\d_]+)", expand=False).str.replace("_", ".", regex=False)
    os_version[(m_iphone | m_ipad) & ios_ver.notna()] = ios_ver
    and_ver = ua_str.str.extract(r"Android ([\d.]+)", expand=False)
    os_version[m_android & and_ver.notna()] = and_ver
    win_ver = ua_str.str.extract(r"Windows NT ([\d.]+)", expand=False)
    os_version[m_windows & win_ver.notna()] = win_ver
    mac_ver = ua_str.str.extract(r"Mac OS X ([\d_]+)", expand=False).str.replace("_", ".", regex=False)
    os_version[m_mac & ~m_ipad & ~m_iphone & mac_ver.notna()] = mac_ver
    os_version[was_null] = None

    # ── device_model ──────────────────────────────────────────────────────────
    # Priority: FBDV tag → Samsung SM-XXXX → iPhone/iPad generic
    device_model = pd.Series(np.nan, index=df.index, dtype=object)
    fbdv = ua_str.str.extract(r"FBDV/([^;]+)", expand=False).str.strip()
    device_model[fbdv.notna()] = fbdv
    samsung_m = ua_str.str.extract(r";\s*(SM-[A-Z0-9]+)\b", expand=False)
    device_model[fbdv.isna() & samsung_m.notna()] = samsung_m
    device_model[fbdv.isna() & samsung_m.isna() & m_iphone] = "iPhone"
    ipad_m = ua_str.str.extract(r"(iPad[\w,]+)", expand=False)
    device_model[fbdv.isna() & samsung_m.isna() & m_ipad & ipad_m.notna()] = ipad_m
    device_model[fbdv.isna() & samsung_m.isna() & m_ipad & ipad_m.isna()]  = "iPad"
    device_model[was_null] = None

    # ── app_source ────────────────────────────────────────────────────────────
    # Instagram overwrites Facebook (24 UAs contain both tokens)
    app_source = pd.Series("None", index=df.index)
    app_source[m_wv & ~m_fb & ~m_ig & ~m_tiktok & ~m_snap] = "Android WebView"
    app_source[m_tiktok]  = "TikTok"
    app_source[m_snap]    = "Snapchat"
    app_source[m_fb]      = "Facebook"
    app_source[m_ig]      = "Instagram"
    app_source[was_null]  = None

    # ── Boolean flags ─────────────────────────────────────────────────────────
    def _bool(mask):
        s = mask.astype("Int8")
        s[was_null] = pd.NA
        return s

    is_in_app_browser = _bool(m_fb | m_ig | m_tiktok | m_snap | m_wv)
    is_facebook       = _bool(m_fb)
    is_instagram      = _bool(m_ig)
    is_webview        = _bool(m_wv | m_fb)

    # ── browser_name ──────────────────────────────────────────────────────────
    browser_name = pd.Series("Unknown", index=df.index)
    browser_name[m_safari]           = "Safari"
    browser_name[m_chrome & ~m_edge] = "Chrome"
    browser_name[m_crios]            = "Chrome"
    browser_name[m_samsung]          = "Samsung Browser"
    browser_name[m_uc]               = "UCBrowser"
    browser_name[m_firefox]          = "Firefox"
    browser_name[m_opera]            = "Opera"
    browser_name[m_edge]             = "Edge"
    browser_name[m_tiktok]           = "TikTok"
    browser_name[m_snap]             = "Snapchat"
    browser_name[m_fb & ~m_ig]       = "Facebook"
    browser_name[m_ig]               = "Instagram"
    browser_name[was_null]           = None

    # ── browser_version ───────────────────────────────────────────────────────
    browser_version = pd.Series(np.nan, index=df.index, dtype=object)
    chrome_ver  = ua_str.str.extract(r"Chrome/([\d.]+)",                expand=False)
    crios_ver   = ua_str.str.extract(r"CriOS/([\d.]+)",                 expand=False)
    safari_ver  = ua_str.str.extract(r"Version/([\d.]+)",               expand=False)
    firefox_ver = ua_str.str.extract(r"(?:Firefox|FxiOS)/([\d.]+)",     expand=False)
    edge_ver    = ua_str.str.extract(r"Edg[Ai/]?(?:OS)?/([\d.]+)",      expand=False)
    opera_ver   = ua_str.str.extract(r"OPR/([\d.]+)",                   expand=False)
    samsung_ver = ua_str.str.extract(r"SamsungBrowser/([\d.]+)",        expand=False)
    uc_ver      = ua_str.str.extract(r"UCBrowser/([\d.]+)",             expand=False)
    fbav_ver    = ua_str.str.extract(r"FBAV/([\d.]+)",                  expand=False)
    ig_ver      = ua_str.str.extract(r"Instagram ([\d.]+)",             expand=False)
    tiktok_ver  = ua_str.str.extract(r"(?:musical_ly|TikTok)_([\d.]+)", expand=False)
    snap_ver    = ua_str.str.extract(r"Snapchat/([\d.]+)",              expand=False)
    browser_version[m_safari & ~m_chrome & ~m_edge] = safari_ver
    browser_version[m_chrome & ~m_edge]             = chrome_ver
    browser_version[m_crios]                        = crios_ver
    browser_version[m_samsung]                      = samsung_ver
    browser_version[m_uc]                           = uc_ver
    browser_version[m_firefox]                      = firefox_ver
    browser_version[m_opera]                        = opera_ver
    browser_version[m_edge]                         = edge_ver
    browser_version[m_tiktok]                       = tiktok_ver
    browser_version[m_snap]                         = snap_ver
    browser_version[m_fb & ~m_ig]                   = fbav_ver
    browser_version[m_ig]                           = ig_ver
    browser_version[was_null]                       = None

    # ── browser_language ──────────────────────────────────────────────────────
    # FBLC tag (Facebook-explicit) takes priority. Top: en_US 38,588 | es_LA 1,180
    fblc_lang        = ua_str.str.extract(r"FBLC/([a-z]{2}_[A-Z]{2})", expand=False)
    gen_lang         = ua_str.str.extract(r"\b([a-z]{2}_[A-Z]{2})\b",  expand=False)
    browser_language = fblc_lang.where(fblc_lang.notna(), gen_lang)
    browser_language[was_null] = None

    # ── Write columns ─────────────────────────────────────────────────────────
    df["device_type"]       = device_type
    df["os_name"]           = os_name
    df["os_version"]        = os_version
    df["device_model"]      = device_model
    df["app_source"]        = app_source
    df["is_in_app_browser"] = is_in_app_browser
    df["is_facebook"]       = is_facebook
    df["is_instagram"]      = is_instagram
    df["is_webview"]        = is_webview
    df["browser_name"]      = browser_name
    df["browser_version"]   = browser_version
    df["browser_language"]  = browser_language

    if debug:
        print(f"  Rows processed        : {len(df)}")
        print(f"  UA missing            : {was_null.sum()}")
        print(f"\n  app_source dist       :\n{df['app_source'].value_counts(dropna=False).to_string()}")
        print(f"\n  device_type dist      :\n{df['device_type'].value_counts(dropna=False).to_string()}")
        print(f"\n  os_name dist          :\n{df['os_name'].value_counts(dropna=False).to_string()}")
        print(f"\n  browser_name dist     :\n{df['browser_name'].value_counts(dropna=False).to_string()}")
        for c in ["is_facebook","is_instagram","is_webview","is_in_app_browser"]:
            print(f"  {c} = 1 : {(df[c] == 1).sum()}")
        print(f"\n  device_model None : {df['device_model'].isna().sum()}")
        print(f"  browser_lang None : {df['browser_language'].isna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 11 — Google IDs Float → String
# ══════════════════════════════════════════════════════════════════════════════

def feat_google_ids(df, debug=True):
    """
    Convert Google ID columns from float64 to string.
    Removes floating point artifact: 123456.0 → "123456".
    Non-numeric strings (e.g. '{adgroupid}') kept as-is. NaN → None.
    """
    if debug:
        print("\n── Feature 11: Google IDs → string ──")

    google_cols = [
        "google_ad_group_id", "google_adwords_id",
        "google_creative_id", "google_form_id",
    ]

    def _to_id_str(x):
        if pd.isnull(x):
            return None
        try:
            return str(int(float(x)))
        except (ValueError, TypeError):
            s = str(x).strip()
            return s if s else None

    for col in google_cols:
        if col in df.columns:
            before_nulls = df[col].isna().sum()
            df[col] = df[col].apply(_to_id_str)
            if debug:
                print(f"  {col}: NaN={before_nulls}, sample={df[col].head(3).tolist()}")
        else:
            if debug:
                print(f"  WARNING: {col} not found — skipping")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE 12 — Comment Features + Credit Scores
# Logic from preprocess_raw_dataset
# ══════════════════════════════════════════════════════════════════════════════

_DEFAULT_COMMENT = (
    "Customer did not provide additional comments."
    "  Please contact the customer to discuss the details of this project."
)

def feat_comments_and_credit(df, debug=True):
    """
    Derive comment and credit score features from raw columns.

    Sourced from preprocess_raw_dataset logic.

    Output columns
    ──────────────
    commentlength       : character length of the comments field (0 if null)
    commentpresent      : 1 if a real comment exists, 0 if empty/default text
    experian_creditscore: integer score extracted from azure debug string -exp: tag
    versium_creditscore : integer score extracted from azure debug string -ver tag
    versium_creditrating: copy of raw versium_creditscore before any backfill
    """
    if debug:
        print("\n── Feature 12: comments + credit scores ──")

    # ── Comment features ──────────────────────────────────────────────────────
    comments_clean = (
        df["comments"].fillna("").astype(str).str.strip()
    )

    df["commentlength"] = comments_clean.str.len()

    df["commentpresent"] = np.where(
        (comments_clean == "") |
        (comments_clean.str.lower() == _DEFAULT_COMMENT.lower()),
        0,   # no real comment
        1    # real comment present
    )

    # ── Credit scores from debug string ───────────────────────────────────────
    # Source column uses snake_case in our pipeline
    debug_col = "azure_credit_filter_v_20_debug"

    if debug_col in df.columns:
        df["experian_creditscore"] = (
            df[debug_col]
            .str.extract(r"-exp:(\d+)", expand=False)
            .astype("Int64")
        )
        df["versium_creditscore"] = (
            df[debug_col]
            .str.extract(r"-ver(\d+)", expand=False)
            .astype("Int64")
        )
    else:
        if debug:
            print(f"  WARNING: {debug_col} not found — credit scores will be null")
        df["experian_creditscore"] = pd.NA
        df["versium_creditscore"]  = pd.NA

    # versium_creditrating = copy of raw versium_creditscore before any backfill
    df["versium_creditrating"] = df["versium_creditscore"].copy()

    if debug:
        print(f"  commentlength  : min={df['commentlength'].min()}  "
              f"max={df['commentlength'].max()}  "
              f"mean={df['commentlength'].mean():.1f}")
        print(f"  commentpresent : 1={( df['commentpresent']==1).sum():,}  "
              f"0={(df['commentpresent']==0).sum():,}")
        print(f"  experian_creditscore : "
              f"filled={df['experian_creditscore'].notna().sum():,}  "
              f"null={df['experian_creditscore'].isna().sum():,}")
        print(f"  versium_creditscore  : "
              f"filled={df['versium_creditscore'].notna().sum():,}  "
              f"null={df['versium_creditscore'].isna().sum():,}")
    return df

def run_feature_engineering(df, debug=True):
    """
    Run the full feature engineering pipeline in order.

    Note: feat_submission_local_hour caches the parsed timestamp in
    _ts_parsed / _ts_has_time columns for reuse by feat_months_since_phone_linked.
    These temp columns are cleaned up at the end.

    Parameters
    ──────────
    df    : input DataFrame
    debug : print per-feature diagnostics (default True)

    Returns
    ───────
    df with all new feature columns added (temp cols removed)
    """
    import time
    t_total = time.time()

    print("=" * 60)
    print("STARTING FEATURE ENGINEERING")
    print(f"Input shape: {df.shape}")
    print("=" * 60)

    df = enrich_zip_centroids(df, debug)
    df = feat_submission_local_hour(df, debug)   # caches _ts_parsed
    df = feat_zip_match(df, debug)
    df = feat_city_match(df, debug)
    df = feat_email_match(df, debug)
    df = feat_first_name_match(df, debug)
    df = feat_months_since_phone_linked(df, debug)  # reuses _ts_parsed
    df = feat_distance_from_zip_centroid(df, debug)
    df = feat_root_domain(df, debug)
    df = feat_timezone_match(df, debug)
    df = feat_user_agent(df, debug)
    df = feat_google_ids(df, debug)
    df = feat_comments_and_credit(df, debug)

    # Clean up temp columns
    df.drop(columns=["_ts_parsed", "_ts_has_time"], errors="ignore", inplace=True)

    new_cols = [
        "submission_local_hour",
        "zip_match", "city_match", "email_match", "first_name_match",
        "months_since_phone_linked", "distance_from_zip_centroid_km",
        "page_root_domain",
        "timezone_match", "is_non_us_timezone", "zip_timezone",
        "device_type", "os_name", "os_version", "device_model",
        "app_source", "is_in_app_browser",
        "is_facebook", "is_instagram", "is_webview",
        "browser_name", "browser_version", "browser_language",
        "google_ad_group_id", "google_adwords_id",
        "google_creative_id", "google_form_id",
        "commentlength", "commentpresent",
        "experian_creditscore", "versium_creditscore", "versium_creditrating",
    ]

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print(f"Output shape : {df.shape}")
    print(f"Total time   : {time.time() - t_total:.2f}s")
    print("\nNull counts:")
    print(df[new_cols].isna().sum().to_string())
    print("=" * 60)
    return df