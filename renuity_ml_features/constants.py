# renuity_ml_features/constants.py
"""
Centralized constants shared across all transformation modules.
Single source of truth — no magic numbers scattered across files.
"""

import re

# ============================================================
# CREDIT SCORE PATTERNS
# ============================================================
RE_EXP_SCORE = re.compile(r"-exp:(\d+)")
RE_VER_SCORE = re.compile(r"-ver(\d+)")
# Updated: handles ZIP+4 format (e.g. "07001-1234") in debug string
RE_DEBUG_ZIP = re.compile(r"zp:(\S+)")


# ============================================================
# TIMEZONE / GEO
# ============================================================
# State abbreviation (uppercase) → canonical America/* timezone.
# Uses America/* format to match timezonefinder output directly.
STATE_TZ = {
    "AL": "America/Chicago",       "AK": "America/Anchorage",
    "AZ": "America/Phoenix",       "AR": "America/Chicago",
    "CA": "America/Los_Angeles",   "CO": "America/Denver",
    "CT": "America/New_York",      "DE": "America/New_York",
    "FL": "America/New_York",      "GA": "America/New_York",
    "HI": "Pacific/Honolulu",      "ID": "America/Denver",
    "IL": "America/Chicago",       "IN": "America/Indiana/Indianapolis",
    "IA": "America/Chicago",       "KS": "America/Chicago",
    "KY": "America/New_York",      "LA": "America/Chicago",
    "ME": "America/New_York",      "MD": "America/New_York",
    "MA": "America/New_York",      "MI": "America/Detroit",
    "MN": "America/Chicago",       "MS": "America/Chicago",
    "MO": "America/Chicago",       "MT": "America/Denver",
    "NE": "America/Chicago",       "NV": "America/Los_Angeles",
    "NH": "America/New_York",      "NJ": "America/New_York",
    "NM": "America/Denver",        "NY": "America/New_York",
    "NC": "America/New_York",      "ND": "America/Chicago",
    "OH": "America/New_York",      "OK": "America/Chicago",
    "OR": "America/Los_Angeles",   "PA": "America/New_York",
    "RI": "America/New_York",      "SC": "America/New_York",
    "SD": "America/Chicago",       "TN": "America/Chicago",
    "TX": "America/Chicago",       "UT": "America/Denver",
    "VT": "America/New_York",      "VA": "America/New_York",
    "WA": "America/Los_Angeles",   "WV": "America/New_York",
    "WI": "America/Chicago",       "WY": "America/Denver",
    "DC": "America/New_York",
}

# Set of all valid US timezone strings (used for is_non_us_timezone check)
US_TIMEZONES = set(STATE_TZ.values())


# ============================================================
# COMMENTS
# ============================================================
NO_COMMENT_TEXT = (
    "Customer did not provide additional comments."
    "  Please contact the customer to discuss the details of this project."
)
