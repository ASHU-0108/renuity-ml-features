# renuity_ml_features/pipeline/batch.py
"""
Single canonical function — all feature engineering in one place, pure pandas.

Both teams share this one function:
  - ML team:  loads CSV (snake_case columns) → calls transform_batch(df) directly
  - API team: receives CamelCase dict → renames keys via CAMEL_TO_SNAKE →
              wraps in 1-row DataFrame → calls transform_batch → extracts row

No feature logic anywhere else. Delete record.py and transformations/.
"""

import numpy as np
import pandas as pd
import pgeocode
import tldextract

from ..constants import (
    NO_COMMENT_TEXT,
    RE_DEBUG_ZIP,
    RE_EXP_SCORE,
    RE_VER_SCORE,
    STATE_TZ,
    US_TIMEZONES,
)

# Lazy TimezoneFinder singleton — shared across calls
_TF = None


def _get_timezone_finder():
    global _TF
    if _TF is None:
        from timezonefinder import TimezoneFinder
        _TF = TimezoneFinder()
    return _TF



def transform_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all feature engineering on a DataFrame with snake_case columns.

    ML team:  pass the DataFrame directly.
    API team: rename your CamelCase dict keys using CAMEL_TO_SNAKE, wrap in
              pd.DataFrame([record]), call this, then do .iloc[0].to_dict().

    Args:
        df: DataFrame with snake_case input columns

    Returns:
        DataFrame with all output feature columns added
    """
    df = df.copy()

    def _col(name):
        """Return column Series, or null Series if column not present."""
        return df[name] if name in df.columns else pd.Series([None] * len(df), index=df.index)

    # ── Pre-step: ZIP centroid enrichment ─────────────────────────────────────
    lat_col = "zip_codescom_lookup_latitude"
    lon_col = "zip_codescom_lookup_longitude"
    missing_mask = (
        _col(lat_col).isna() &
        _col("zip").notna() &
        (_col("zip").astype(str).str.strip() != "00000")
    )
    if missing_mask.any():
        missing_zips = df.loc[missing_mask, "zip"].astype(str).str.zfill(5).unique()
        nomi    = pgeocode.Nominatim("us")
        results = nomi.query_postal_code(missing_zips.tolist())
        zip_lat_map = pd.Series(results["latitude"].values,  index=missing_zips)
        zip_lon_map = pd.Series(results["longitude"].values, index=missing_zips)
        fill_zips = df["zip"].astype(str).str.zfill(5)
        if lat_col not in df.columns:
            df[lat_col] = np.nan
        if lon_col not in df.columns:
            df[lon_col] = np.nan
        df.loc[missing_mask, lat_col] = fill_zips[missing_mask].map(zip_lat_map)
        df.loc[missing_mask, lon_col] = fill_zips[missing_mask].map(zip_lon_map)

    # ── Credit scores ─────────────────────────────────────────────────────────
    debug  = _col("azure_credit_filter_v_20_debug")
    zip_s  = _col("zip")

    df["experian_creditscore"] = (
        debug.fillna("").str.extract(RE_EXP_SCORE, expand=False).astype("Int64")
    )
    df["versium_creditscore"] = (
        debug.fillna("").str.extract(RE_VER_SCORE, expand=False).astype("Int64")
    )
    df["versium_creditrating"] = (
        debug.fillna("").str.extract(r"-ver([A-Da-d])\b", expand=False).str.upper()
    )

    def _norm_zip(s):
        s2 = s.where(s.notna(), other="").astype(str)
        return s2.str.strip().str.split("-").str[0].str.zfill(5).str[:5].where(s.notna())

    ext_zip  = _norm_zip(debug.fillna("").str.extract(RE_DEBUG_ZIP, expand=False))
    form_zip = _norm_zip(zip_s)
    df["zip_match"] = np.where(
        ext_zip.isna() | form_zip.isna(),
        np.nan,
        (ext_zip == form_zip).astype(int),
    )

    # ── Trestle identity matches ──────────────────────────────────────────────
    def _vmatch(form, trestle):
        f    = form.astype(str).str.strip().str.lower().where(form.notna())
        t    = trestle.astype(str).str.strip().str.lower().where(trestle.notna())
        both = form.isna() | trestle.isna()
        return pd.Series(np.where(both, np.nan, (f == t).astype(int)), index=form.index)

    df["city_match"]       = _vmatch(_col("lp_city"),    _col("azure_credit_filter_v_20_trestle_city"))
    df["email_match"]      = _vmatch(_col("email"),      _col("azure_credit_filter_v_20_trestle_email"))
    df["first_name_match"] = _vmatch(_col("first_name"), _col("azure_credit_filter_v_20_trestle_first_name"))

    # ── User agent ────────────────────────────────────────────────────────────
    user_agent    = _col("trustedform_user_agent")
    was_null      = user_agent.isna()
    ua_str        = user_agent.fillna("").astype(str)

    m_iphone      = ua_str.str.contains("iPhone",                             na=False)
    m_ipad        = ua_str.str.contains("iPad",                               na=False)
    m_android     = ua_str.str.contains("Android",                            na=False)
    m_windows     = ua_str.str.contains("Windows NT",                         na=False)
    m_mac         = ua_str.str.contains("Mac OS X",                           na=False)
    m_chromeos    = ua_str.str.contains("CrOS",                               na=False)
    m_linux       = ua_str.str.contains(r"X11.*Linux|Linux x86_64", regex=True, na=False) & ~m_android
    m_mobile_kw   = ua_str.str.contains("Mobile",                             na=False)
    m_fbid_phone  = ua_str.str.contains("FBID/phone",                         na=False)
    m_fbid_tablet = ua_str.str.contains("FBID/tablet",                        na=False)
    m_fb     = ua_str.str.contains(r"FBAN|FBIOS|FBAV|FB_IAB|MetaIAB",        regex=True, na=False)
    m_ig     = ua_str.str.contains("Instagram",                               na=False)
    m_tiktok = ua_str.str.contains(r"musical_ly|TikTok/|BytedanceWebview",    regex=True, na=False)
    m_snap   = ua_str.str.contains("Snapchat",                                na=False)
    m_wv     = ua_str.str.contains(r";\s*wv\b",                               regex=True, na=False)
    m_safari  = ua_str.str.contains("Safari",                                 na=False)
    m_chrome  = ua_str.str.contains(r"Chrome/",                               regex=True, na=False)
    m_crios   = ua_str.str.contains("CriOS",                                  na=False)
    m_firefox = ua_str.str.contains(r"Firefox/|FxiOS",                        regex=True, na=False)
    m_edge    = ua_str.str.contains(r"Edg/|EdgA/|EdgiOS",                     regex=True, na=False)
    m_opera   = ua_str.str.contains(r"OPR/|OPiOS|Opera",                      regex=True, na=False)
    m_samsung = ua_str.str.contains("SamsungBrowser",                         na=False)
    m_uc      = ua_str.str.contains(r"UCBrowser|UCWEB",                       regex=True, na=False)

    device_type = pd.Series("desktop", index=ua_str.index)
    device_type[m_android & ~m_mobile_kw] = "tablet"
    device_type[m_android & m_mobile_kw]  = "phone"
    device_type[m_ipad]                   = "tablet"
    device_type[m_iphone]                 = "phone"
    device_type[m_fbid_tablet]            = "tablet"
    device_type[m_fbid_phone]             = "phone"
    device_type[was_null]                 = None

    os_name = pd.Series("Unknown", index=ua_str.index)
    os_name[m_linux]    = "Linux"
    os_name[m_windows]  = "Windows"
    os_name[m_mac]      = "macOS"
    os_name[m_chromeos] = "ChromeOS"
    os_name[m_android]  = "Android"
    os_name[m_iphone]   = "iOS"
    os_name[m_ipad]     = "iPadOS"
    os_name[was_null]   = None

    os_version = pd.Series(np.nan, index=ua_str.index, dtype=object)
    ios_ver = ua_str.str.extract(r"CPU (?:iPhone )?OS ([\d_]+)", expand=False).str.replace("_", ".", regex=False)
    os_version[(m_iphone | m_ipad) & ios_ver.notna()] = ios_ver
    and_ver = ua_str.str.extract(r"Android ([\d.]+)", expand=False)
    os_version[m_android & and_ver.notna()] = and_ver
    win_ver = ua_str.str.extract(r"Windows NT ([\d.]+)", expand=False)
    os_version[m_windows & win_ver.notna()] = win_ver
    mac_ver = ua_str.str.extract(r"Mac OS X ([\d_]+)", expand=False).str.replace("_", ".", regex=False)
    os_version[m_mac & ~m_ipad & ~m_iphone & mac_ver.notna()] = mac_ver

    device_model = pd.Series(np.nan, index=ua_str.index, dtype=object)
    fbdv      = ua_str.str.extract(r"FBDV/([^;]+)", expand=False).str.strip()
    samsung_m = ua_str.str.extract(r";\s*(SM-[A-Z0-9]+)\b", expand=False)
    ipad_m    = ua_str.str.extract(r"(iPad[\w,]+)", expand=False)
    device_model[fbdv.notna()]                                               = fbdv
    device_model[fbdv.isna() & samsung_m.notna()]                           = samsung_m
    device_model[fbdv.isna() & samsung_m.isna() & m_iphone]                 = "iPhone"
    device_model[fbdv.isna() & samsung_m.isna() & m_ipad & ipad_m.notna()] = ipad_m
    device_model[fbdv.isna() & samsung_m.isna() & m_ipad & ipad_m.isna()]  = "iPad"

    app_source = pd.Series(None, index=ua_str.index, dtype=object)
    app_source[m_wv & ~m_fb & ~m_ig & ~m_tiktok & ~m_snap] = "Android WebView"
    app_source[m_tiktok] = "TikTok"
    app_source[m_snap]   = "Snapchat"
    app_source[m_fb]     = "Facebook"
    app_source[m_ig]     = "Instagram"
    app_source[was_null] = None

    def _bool_flag(mask):
        s = mask.astype("Int8")
        s[was_null] = pd.NA
        return s

    is_in_app_browser = _bool_flag(m_fb | m_ig | m_tiktok | m_snap | m_wv)
    is_facebook       = _bool_flag(m_fb)
    is_instagram      = _bool_flag(m_ig)
    is_webview        = _bool_flag(m_wv)

    browser_name = pd.Series("Unknown", index=ua_str.index)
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

    browser_version = pd.Series(np.nan, index=ua_str.index, dtype=object)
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

    # browser_language — 4-level priority, hyphen format normalised to underscore
    fblc_lang   = ua_str.str.extract(r"FBLC/([a-z]{2}_[A-Z]{2})",    expand=False)
    ig_lang     = ua_str.str.extract(r";\s*([a-z]{2}_[A-Z]{2})\s*;", expand=False)
    under_lang  = ua_str.str.extract(r"\b([a-z]{2}_[A-Z]{2})\b",     expand=False)
    hyphen_lang = (
        ua_str.str.extract(r"\b([a-z]{2}-[A-Za-z]{2})\b", expand=False)
              .map(lambda x: x[:2] + "_" + x[3:].upper() if isinstance(x, str) else x)
    )
    browser_language = fblc_lang.fillna(ig_lang).fillna(under_lang).fillna(hyphen_lang)
    browser_language[was_null] = None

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

    # ── Haversine distance from ZIP centroid ──────────────────────────────────
    tf_lat  = pd.to_numeric(_col("trustedform_latitude"),        errors="coerce")
    tf_lon  = pd.to_numeric(_col("trustedform_longitude"),       errors="coerce")
    zip_lat = pd.to_numeric(_col("zip_codescom_lookup_latitude"),  errors="coerce")
    zip_lon = pd.to_numeric(_col("zip_codescom_lookup_longitude"), errors="coerce")

    lat1 = np.radians(tf_lat)
    lon1 = np.radians(tf_lon)
    lat2 = np.radians(zip_lat)
    lon2 = np.radians(zip_lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a    = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist = (6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))).round(4)
    dist[tf_lat.isna() | tf_lon.isna() | zip_lat.isna() | zip_lon.isna()] = np.nan
    df["distance_from_zip_centroid_km"] = dist

    # ── Timezone match ────────────────────────────────────────────────────────
    tf_tz     = _col("trustedform_time_zone")
    tf_finder = _get_timezone_finder()

    lat_r = zip_lat.round(0)
    lon_r = zip_lon.round(0)
    unique_pairs = pd.DataFrame({"lat": lat_r, "lon": lon_r}).dropna().drop_duplicates()
    unique_pairs["tz"] = [
        tf_finder.timezone_at(lat=row.lat, lng=row.lon)
        for _, row in unique_pairs.iterrows()
    ]
    tz_map = {(row.lat, row.lon): row.tz for _, row in unique_pairs.iterrows()}

    zip_tz = pd.Series(
        [tz_map.get((la, lo)) if pd.notnull(la) else None for la, lo in zip(lat_r, lon_r)],
        index=df.index,
    )

    tf_tz_clean = tf_tz.astype(str).str.strip().where(tf_tz.notna())

    tz_for_non_us = tf_tz_clean.where(tf_tz_clean.notna(), zip_tz)
    is_non_us = tz_for_non_us.map(lambda x: pd.NA if pd.isna(x) else int(x not in US_TIMEZONES))

    both_present = tf_tz_clean.notna() & zip_tz.notna()
    matches      = both_present & (is_non_us == 0) & (tf_tz_clean == zip_tz)
    tz_match     = pd.Series(
        np.where(
            ~both_present, np.nan,
            np.where(is_non_us == 1, 0, np.where(matches, 1, 0))
        ),
        index=df.index,
    )

    df["timezone_match"]     = tz_match
    df["is_non_us_timezone"] = is_non_us
    df["zip_timezone"]       = zip_tz

    # ── Submission hour ───────────────────────────────────────────────────────
    ts_series = _col("submission_timestamp")
    state_s   = _col("state")

    ts_str = ts_series.astype(str).str.strip()
    ts_str = ts_str.where(
        ~ts_str.str.lower().isin(["nan", "none", "null", "nat", ""]), other=np.nan
    )

    m_ddmmyyyy  = ts_str.str.match(r"^\d{2}-\d{2}-\d{4}$", na=False)
    parsed_ddmm = pd.to_datetime(ts_str.where(m_ddmmyyyy), format="%d-%m-%Y", errors="coerce")

    m_unix         = ts_str.str.match(r"^\d{9,13}(\.\d+)?$", na=False) & ~m_ddmmyyyy
    unix_vals      = pd.to_numeric(ts_str.where(m_unix), errors="coerce")
    parsed_unix_s  = pd.to_datetime(unix_vals.where(unix_vals <= 1e11), unit="s",  errors="coerce", utc=False)
    parsed_unix_ms = pd.to_datetime(unix_vals.where(unix_vals >  1e11), unit="ms", errors="coerce", utc=False)
    parsed_unix    = parsed_unix_s.fillna(parsed_unix_ms)

    ts_generic     = ts_str.where(~m_ddmmyyyy & ~m_unix).str.replace(r"Z$", "+00:00", regex=True)
    parsed_generic = pd.to_datetime(ts_generic, errors="coerce", utc=False)
    if hasattr(parsed_generic.dt, "tz") and parsed_generic.dt.tz is not None:
        parsed_generic = parsed_generic.dt.tz_localize(None)

    parsed     = parsed_ddmm.fillna(parsed_unix).fillna(parsed_generic)
    m_yyyymmdd = ts_str.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    m_mmddyyyy = ts_str.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$", na=False)
    has_time   = parsed.notna() & ~m_ddmmyyyy & ~m_yyyymmdd & ~m_mmddyyyy

    ts_utc = parsed.dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")

    # ZIP centroid TZ first — handles multi-TZ states (TX, FL).
    # Falls back to STATE_TZ where centroid is missing.
    state_tz_map = state_s.astype(str).str.strip().str.upper().map(STATE_TZ)
    local_tz     = zip_tz.where(zip_tz.notna(), state_tz_map)

    hour = pd.Series(np.nan, index=ts_series.index)
    hour[~has_time & parsed.notna()] = -1
    for tz in local_tz.dropna().unique():
        mask = has_time & (local_tz == tz) & ts_utc.notna()
        if mask.any():
            hour[mask] = ts_utc[mask].dt.tz_convert(tz).dt.hour

    df["submission_local_hour"] = hour.astype("Int64")
    df["day_of_week"] = parsed.dt.dayofweek.where(parsed.notna(), other=np.nan)

    # ── Months since phone linked ─────────────────────────────────────────────
    link_date = _col("azure_credit_filter_v_20_trestle_link_to_phone_start_date")

    phone_start = pd.to_datetime(
        link_date, format="%a %b %d %Y %H:%M:%S GMT%z", errors="coerce", utc=True
    )
    diff_months = (ts_utc - phone_start).dt.total_seconds() / (30.44 * 24 * 3600)
    diff_months = diff_months.where(diff_months >= 0, other=np.nan)
    df["months_since_phone_linked"] = diff_months.round(2)

    # ── Root domain ───────────────────────────────────────────────────────────
    page_url = _col("trustedform_page_url")

    def _extract_domain(url):
        if pd.isnull(url) or not str(url).strip():
            return None
        try:
            ext    = tldextract.extract(str(url).strip())
            domain = getattr(ext, "top_domain_under_public_suffix", None) or ext.registered_domain
            return domain if domain else None
        except Exception:
            return None

    df["page_root_domain"] = pd.Series(
        [_extract_domain(v) for v in page_url], index=df.index, dtype=object
    )

    # ── Comments ──────────────────────────────────────────────────────────────
    comments = _col("comments")
    text     = comments.fillna("").astype(str).str.strip()
    df["commentlength"]  = text.str.len()
    df["commentpresent"] = np.where(
        (text == "") | (text.str.lower() == NO_COMMENT_TEXT.lower()), 0, 1
    )

    # ── Google IDs ────────────────────────────────────────────────────────────
    def _convert_id(value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        try:
            return str(int(float(value)))
        except (ValueError, TypeError):
            s = str(value).strip()
            return s if s else None

    for col in ["google_ad_group_id", "google_adwords_id", "google_creative_id", "google_form_id"]:
        if col in df.columns:
            df[col] = pd.Series([_convert_id(v) for v in df[col]], index=df.index, dtype=object)

    return df
