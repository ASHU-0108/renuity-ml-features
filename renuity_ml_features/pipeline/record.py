# renuity_ml_features/pipeline/record.py
"""
API team pipeline — single record processing using pure Python dicts.
Zero pandas dependency. All feature logic implemented directly here.

API record keys use CamelCase (as received from the lead intake service).
Singletons (TimezoneFinder) are shared with geo.py — load once, used by both paths.
"""

import re
from datetime import datetime, timezone
from math import atan2, cos, radians, sin, sqrt
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import tldextract

from ..constants import (
    NO_COMMENT_TEXT,
    RE_DEBUG_ZIP,
    RE_EXP_SCORE,
    RE_VER_SCORE,
    STATE_TZ,
    US_TIMEZONES,
)
from ..transformations._utils import _is_missing
from ..transformations.geo import _get_timezone_finder
from ..transformations.google_ids import convert_google_id_value, GOOGLE_ID_COLUMNS

# Pre-build ZoneInfo cache to avoid repeated lookups
_ZONE_CACHE: Dict[str, ZoneInfo] = {tz: ZoneInfo(tz) for tz in set(STATE_TZ.values())}


# ============================================================
# INTERNAL HELPERS — one per feature group
# ============================================================

def _extract_credit_scores(debug_data: Any, addr_zip: Any) -> dict:
    res = {
        "experian_creditscore": None,
        "versium_creditscore":  None,
        "versium_creditrating": None,
        "zip_match":            None,
    }
    if _is_missing(debug_data):
        return res

    d = str(debug_data).strip()
    if m := RE_EXP_SCORE.search(d):
        res["experian_creditscore"] = int(m.group(1))
    if m := RE_VER_SCORE.search(d):
        res["versium_creditscore"]  = int(m.group(1))
        res["versium_creditrating"] = res["versium_creditscore"]
    if (m := RE_DEBUG_ZIP.search(d)) and not _is_missing(addr_zip):
        debug_zip = m.group(1).split("-")[0].zfill(5)[:5]
        form_zip  = str(addr_zip).strip().split("-")[0].zfill(5)[:5]
        res["zip_match"] = 1 if debug_zip == form_zip else 0
    return res


def _compute_trestle_matches(lp_city, email, first_name,
                              trestle_city, trestle_email, trestle_first_name) -> dict:
    def _match(a, b):
        if _is_missing(a) or _is_missing(b):
            return None
        a_s, b_s = str(a).strip().lower(), str(b).strip().lower()
        if not a_s or not b_s:
            return None
        return 1 if a_s == b_s else 0

    return {
        "city_match":       _match(lp_city,     trestle_city),
        "email_match":      _match(email,        trestle_email),
        "first_name_match": _match(first_name,   trestle_first_name),
    }


def _parse_user_agent(user_agent: Any) -> dict:
    null_ua = _is_missing(user_agent)
    ua = "" if null_ua else str(user_agent)

    # device_type
    device_type = "desktop"
    if "Android"    in ua: device_type = "phone" if "Mobile" in ua else "tablet"
    if "iPad"       in ua: device_type = "tablet"
    if "iPhone"     in ua: device_type = "phone"
    if "FBID/tablet" in ua: device_type = "tablet"
    if "FBID/phone"  in ua: device_type = "phone"

    # os_name
    os_name = "Unknown"
    if re.search(r"X11.*Linux|Linux x86_64", ua) and "Android" not in ua: os_name = "Linux"
    if "Windows NT" in ua: os_name = "Windows"
    if "Mac OS X"   in ua: os_name = "macOS"
    if "CrOS"       in ua: os_name = "ChromeOS"
    if "Android"    in ua: os_name = "Android"
    if "iPhone"     in ua: os_name = "iOS"
    if "iPad"       in ua: os_name = "iPadOS"

    # os_version
    os_version = None
    if os_name in ("iOS", "iPadOS"):
        m = re.search(r"CPU (?:iPhone )?OS ([\d_]+)", ua)
        if m: os_version = m.group(1).replace("_", ".")
    elif os_name == "Android":
        m = re.search(r"Android ([\d.]+)", ua)
        if m: os_version = m.group(1)
    elif os_name == "Windows":
        m = re.search(r"Windows NT ([\d.]+)", ua)
        if m: os_version = m.group(1)
    elif os_name == "macOS":
        m = re.search(r"Mac OS X ([\d_]+)", ua)
        if m: os_version = m.group(1).replace("_", ".")

    # device_model
    device_model = None
    m = re.search(r"FBDV/([^;]+)", ua)
    if m:
        device_model = m.group(1).strip()
    else:
        m = re.search(r";\s*(SM-[A-Z0-9]+)\b", ua)
        if m:
            device_model = m.group(1)
        elif "iPhone" in ua:
            device_model = "iPhone"
        elif "iPad" in ua:
            m = re.search(r"(iPad[\w,]+)", ua)
            device_model = m.group(1) if m else "iPad"

    # app source flags
    m_fb     = bool(re.search(r"FBAN|FBIOS|FBAV|FB_IAB|MetaIAB", ua))
    m_ig     = "Instagram" in ua
    m_tiktok = bool(re.search(r"musical_ly|TikTok/|BytedanceWebview", ua))
    m_snap   = "Snapchat" in ua
    m_wv     = bool(re.search(r";\s*wv\b", ua))

    app_source = "None"
    if m_wv and not any([m_fb, m_ig, m_tiktok, m_snap]): app_source = "Android WebView"
    if m_tiktok: app_source = "TikTok"
    if m_snap:   app_source = "Snapchat"
    if m_fb:     app_source = "Facebook"
    if m_ig:     app_source = "Instagram"

    def _flag(cond): return None if null_ua else (1 if cond else 0)

    is_in_app_browser = _flag(m_fb or m_ig or m_tiktok or m_snap or m_wv)
    is_facebook       = _flag(m_fb)
    is_instagram      = _flag(m_ig)
    is_webview        = _flag(m_wv or m_fb)

    # browser_name
    browser_name = "Unknown"
    if "Safari"         in ua:                                          browser_name = "Safari"
    if "Chrome/"        in ua and not re.search(r"Edg/|EdgA/|EdgiOS", ua): browser_name = "Chrome"
    if "CriOS"          in ua:                                          browser_name = "Chrome"
    if "SamsungBrowser" in ua:                                          browser_name = "Samsung Browser"
    if re.search(r"UCBrowser|UCWEB", ua):                               browser_name = "UCBrowser"
    if re.search(r"Firefox/|FxiOS", ua):                                browser_name = "Firefox"
    if re.search(r"OPR/|OPiOS|Opera", ua):                              browser_name = "Opera"
    if re.search(r"Edg/|EdgA/|EdgiOS", ua):                             browser_name = "Edge"
    if m_tiktok:                                                        browser_name = "TikTok"
    if m_snap:                                                          browser_name = "Snapchat"
    if m_fb and not m_ig:                                               browser_name = "Facebook"
    if m_ig:                                                            browser_name = "Instagram"

    # browser_version
    browser_version = None
    _ver_map = [
        (not m_fb and not m_ig and not m_tiktok and not m_snap and "Chrome/" in ua, r"Chrome/([\d.]+)"),
        ("CriOS" in ua,                              r"CriOS/([\d.]+)"),
        ("Safari" in ua and "Chrome/" not in ua,     r"Version/([\d.]+)"),
        ("SamsungBrowser" in ua,                     r"SamsungBrowser/([\d.]+)"),
        (bool(re.search(r"UCBrowser|UCWEB", ua)),    r"UCBrowser/([\d.]+)"),
        (bool(re.search(r"Firefox/|FxiOS", ua)),     r"(?:Firefox|FxiOS)/([\d.]+)"),
        ("OPR/" in ua,                               r"OPR/([\d.]+)"),
        (bool(re.search(r"Edg/|EdgA/|EdgiOS", ua)), r"Edg[Ai/]?(?:OS)?/([\d.]+)"),
        (m_tiktok,                                   r"(?:musical_ly|TikTok)_([\d.]+)"),
        (m_snap,                                     r"Snapchat/([\d.]+)"),
        (m_fb and not m_ig,                          r"FBAV/([\d.]+)"),
        (m_ig,                                       r"Instagram ([\d.]+)"),
    ]
    for cond, pat in _ver_map:
        if cond:
            m = re.search(pat, ua)
            if m:
                browser_version = m.group(1)
                break

    # browser_language
    browser_language = None
    m = re.search(r"FBLC/([a-z]{2}_[A-Z]{2})", ua)
    if m:
        browser_language = m.group(1)
    else:
        m = re.search(r"\b([a-z]{2}_[A-Z]{2})\b", ua)
        if m: browser_language = m.group(1)

    if null_ua:
        device_type = os_name = browser_name = app_source = None

    return {
        "device_type":       device_type,
        "os_name":           os_name,
        "os_version":        os_version,
        "device_model":      device_model,
        "app_source":        app_source,
        "is_in_app_browser": is_in_app_browser,
        "is_facebook":       is_facebook,
        "is_instagram":      is_instagram,
        "is_webview":        is_webview,
        "browser_name":      browser_name,
        "browser_version":   browser_version,
        "browser_language":  browser_language,
    }


def _compute_distance_km(tf_lat, tf_lon, zip_lat, zip_lon) -> Optional[float]:
    if any(_is_missing(v) for v in [tf_lat, tf_lon, zip_lat, zip_lon]):
        return None
    try:
        lat1, lon1, lat2, lon2 = (radians(float(v)) for v in [tf_lat, tf_lon, zip_lat, zip_lon])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        return round(6371.0 * 2 * atan2(sqrt(a), sqrt(max(0.0, 1 - a))), 4)
    except Exception:
        return None


def _compute_timezone_match(tf_tz, zip_lat, zip_lon) -> dict:
    zip_tz = None
    if not _is_missing(zip_lat) and not _is_missing(zip_lon):
        try:
            zip_tz = _get_timezone_finder().timezone_at(lat=float(zip_lat), lng=float(zip_lon))
        except Exception:
            pass

    if _is_missing(tf_tz):
        return {"timezone_match": None, "is_non_us_timezone": None, "zip_timezone": zip_tz}

    is_non_us = int(tf_tz not in US_TIMEZONES)
    if zip_tz is None:
        tz_match = None
    elif is_non_us:
        tz_match = 0
    else:
        tz_match = 1 if tf_tz == zip_tz else 0

    return {"timezone_match": tz_match, "is_non_us_timezone": is_non_us, "zip_timezone": zip_tz}


def _parse_timestamp_scalar(ts):
    """Returns (datetime_utc_naive, has_time). Pure Python, no pandas."""
    if _is_missing(ts):
        return None, False
    s = str(ts).strip()
    if s.lower() in ("nan", "none", "null", "nat", ""):
        return None, False

    # DD-MM-YYYY
    if re.match(r"^\d{2}-\d{2}-\d{4}$", s):
        try: return datetime.strptime(s, "%d-%m-%Y"), False
        except ValueError: pass

    # Unix timestamp
    if re.match(r"^\d{9,13}(\.\d+)?$", s):
        try:
            val  = float(s)
            dt   = datetime.fromtimestamp(val / 1000 if val > 1e11 else val, tz=timezone.utc)
            return dt.replace(tzinfo=None), True
        except (OSError, OverflowError, ValueError): pass

    # YYYY-MM-DD bare
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        try: return datetime.strptime(s, "%Y-%m-%d"), False
        except ValueError: pass

    # MM/DD/YYYY bare
    if re.match(r"^\d{1,2}/\d{1,2}/\d{4}$", s):
        try: return datetime.strptime(s, "%m/%d/%Y"), False
        except ValueError: pass

    # ISO8601 / generic
    try:
        s_clean = re.sub(r"Z$", "+00:00", s)
        dt = datetime.fromisoformat(s_clean)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt, True
    except ValueError: pass

    # Legacy formats
    for fmt in ("%m-%d-%Y %H:%M", "%a %b %d %Y %H:%M:%S GMT%z", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt, True
        except ValueError: continue

    return None, False


def _compute_submission_hour(submission_timestamp, state) -> Optional[int]:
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


def _compute_months_since_linked(link_date_str, submission_timestamp) -> Optional[float]:
    if _is_missing(link_date_str) or _is_missing(submission_timestamp):
        return None
    sub_dt, _ = _parse_timestamp_scalar(submission_timestamp)
    if sub_dt is None:
        return None
    phone_dt = None
    for fmt in ("%a %b %d %Y %H:%M:%S GMT%z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d"):
        try:
            phone_dt = datetime.strptime(str(link_date_str).strip(), fmt)
            if phone_dt.tzinfo is not None:
                phone_dt = phone_dt.astimezone(timezone.utc).replace(tzinfo=None)
            break
        except ValueError: continue
    if phone_dt is None:
        return None
    diff = (sub_dt - phone_dt).total_seconds() / (30.44 * 24 * 3600)
    return round(diff, 2) if diff >= 0 else None


def _extract_root_domain(page_url) -> Optional[str]:
    if _is_missing(page_url) or not str(page_url).strip():
        return None
    try:
        ext    = tldextract.extract(str(page_url).strip())
        domain = getattr(ext, "top_domain_under_public_suffix", None) or ext.registered_domain
        return domain if domain else None
    except Exception:
        return None


def _compute_comment_features(comments) -> dict:
    text = ("" if _is_missing(comments) else str(comments)).strip()
    return {
        "commentlength":  len(text),
        "commentpresent": 0 if (not text or text.lower() == NO_COMMENT_TEXT.lower()) else 1,
    }


def _convert_google_ids(record: dict) -> dict:
    for key in GOOGLE_ID_COLUMNS:
        if key in record:
            record[key] = convert_google_id_value(record[key])
    return record


def _map_questions(search_terms, question_mapping: dict) -> dict:
    if _is_missing(search_terms) or not isinstance(search_terms, list):
        return {}
    out = {}
    for item in search_terms:
        if not isinstance(item, dict):
            continue
        q = item.get("question", "")
        a = item.get("answer", "")
        if q and q in question_mapping:
            out[question_mapping[q]] = a
    return out


# ============================================================
# PUBLIC API
# ============================================================

def transform_record(
    record: Dict[str, Any],
    question_mapping: Dict[str, str],
) -> Dict[str, Any]:
    """
    Run all feature engineering on a single lead dict.
    Pure Python — zero pandas dependency.

    Args:
        record:           raw lead dict with CamelCase keys
        question_mapping: maps question text → standardised field name

    Returns:
        enriched record dict with all output fields added
    """
    r = record.copy()

    r.update(_extract_credit_scores(
        r.get("AzureCreditFilterV20Debug"),
        r.get("Zip"),
    ))

    r.update(_compute_trestle_matches(
        lp_city=r.get("LpCity"),
        email=r.get("Email"),
        first_name=r.get("FirstName"),
        trestle_city=r.get("AzureCreditFilterV20TrestleCity"),
        trestle_email=r.get("AzureCreditFilterV20TrestleEmail"),
        trestle_first_name=r.get("AzureCreditFilterV20TrestleFirstName"),
    ))

    r.update(_parse_user_agent(r.get("TrustedFormUserAgent")))

    r["distance_from_zip_centroid_km"] = _compute_distance_km(
        r.get("TrustedFormLatitude"),
        r.get("TrustedFormLongitude"),
        r.get("ZipCodesComLookupLatitude"),
        r.get("ZipCodesComLookupLongitude"),
    )

    r.update(_compute_timezone_match(
        r.get("TrustedFormTimeZone"),
        r.get("ZipCodesComLookupLatitude"),
        r.get("ZipCodesComLookupLongitude"),
    ))

    r["submission_local_hour"] = _compute_submission_hour(
        r.get("SubmissionTimestamp"),
        r.get("State"),
    )

    r["months_since_phone_linked"] = _compute_months_since_linked(
        r.get("AzureCreditFilterV20TrestleLinkToPhoneStartDate"),
        r.get("SubmissionTimestamp"),
    )

    r["page_root_domain"] = _extract_root_domain(r.get("TrustedFormPageUrl"))

    r.update(_compute_comment_features(r.get("Comments")))

    r = _convert_google_ids(r)

    r.update(_map_questions(r.get("SearchTerms"), question_mapping))

    return r
