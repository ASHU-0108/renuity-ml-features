# tests/conftest.py
"""
Shared fixtures for all test modules.

Sample data covers 4 rows:
  Row 0 — TX mobile Facebook/iPhone lead, all fields populated
  Row 1 — CA desktop Chrome/Windows lead, non-US timezone, city mismatch
  Row 2 — NY date-only timestamp, Instagram/Samsung Android
  Row 3 — Fully null row (missing-value handling)
"""

import importlib.util
import pathlib
import sys

import pandas as pd
import pytest

# ── Project root ────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).parent.parent

# ── Shared UA strings (used in both conftest and unit tests) ─────────────────
UA_FACEBOOK_IPHONE = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 "
    "[FBAN/FBIOS;FBDV/iPhone15,2;FBMD/iPhone;FBSN/iOS;FBSV/17.4;"
    "FBSS/3;FBID/phone;FBLC/en_US;FBOP/5]"
)
UA_CHROME_WINDOWS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
UA_INSTAGRAM_SAMSUNG = (
    "Mozilla/5.0 (Linux; Android 13; SM-S918B) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Mobile Safari/537.36 "
    "Instagram 310.0.0.41.109"
)


@pytest.fixture(scope="session")
def sample_df():
    """4-row DataFrame with all INPUT_FIELDS columns pre-populated."""
    data = {
        # ── Timestamps ──────────────────────────────────────────────────────
        "submission_timestamp": [
            "2024-06-15T20:00:00Z",   # R0: ISO8601 UTC → TX CDT hour=15
            "2024-03-10T18:30:00Z",   # R1: ISO8601 UTC → CA PDT hour=11
            "2024-01-20",             # R2: date-only   → hour=-1
            None,                     # R3: missing
        ],
        # ── Location ────────────────────────────────────────────────────────
        "state": ["TX", "CA", "NY", None],
        "zip":   ["75001", "90210", "10001", None],
        "lp_city": ["Addison", "Los Angeles", "New York", None],
        # ── ZIP centroids (pre-filled so pgeocode is not called) ─────────────
        "zip_codescom_lookup_latitude":  [32.9546,  34.0901,  40.7484,  None],
        "zip_codescom_lookup_longitude": [-96.8344, -118.4065, -73.9967, None],
        # ── TrustedForm coords ───────────────────────────────────────────────
        "trustedform_latitude":  [32.9600,  34.0500,  40.7489,  None],
        "trustedform_longitude": [-96.8400, -118.2500, -73.9972, None],
        # ── TrustedForm browser info ─────────────────────────────────────────
        "trustedform_time_zone": [
            "America/Chicago",    # R0: matches TX → timezone_match=1
            "Europe/London",      # R1: non-US      → is_non_us_timezone=1
            "America/New_York",   # R2: matches NY  → timezone_match=1
            None,                 # R3: missing
        ],
        "trustedform_page_url": [
            "https://www.kohlersafeshowers.com/lp-general",
            "https://bath-fitter.com/en-us/locations/california",
            "https://www.rebaath.com/get-started?utm_source=google",
            None,
        ],
        "trustedform_user_agent": [
            UA_FACEBOOK_IPHONE,
            UA_CHROME_WINDOWS,
            UA_INSTAGRAM_SAMSUNG,
            None,
        ],
        # ── Identity ─────────────────────────────────────────────────────────
        "first_name": ["Maria",  "James",  "Patricia", None],
        "email":      [
            "maria.garcia@gmail.com",
            "james.smith@yahoo.com",
            "patricia.jones@hotmail.com",
            None,
        ],
        # ── Azure / Trestle debug ─────────────────────────────────────────────
        "azure_credit_filter_v_20_debug": [
            "zp:75001 ct:Addison em:maria.garcia@gmail.com fn:Maria -exp:720 -ver680",
            "zp:90210 ct:Beverly Hills em:james.smith@yahoo.com fn:James -exp:640 -ver590",
            "zp:10001 ct:New York em:patricia.jones@hotmail.com fn:Patricia -exp:710 -ver650",
            None,
        ],
        "azure_credit_filter_v_20_trestle_city":       ["Addison",      "Beverly Hills", "New York",                  None],
        "azure_credit_filter_v_20_trestle_email":      ["maria.garcia@gmail.com", "james.smith@yahoo.com", "patricia.jones@hotmail.com", None],
        "azure_credit_filter_v_20_trestle_first_name": ["Maria",        "James",         "Patricia",                  None],
        "azure_credit_filter_v_20_trestle_link_to_phone_start_date": [
            "Mon Jan 15 2024 10:00:00 GMT+0000",   # R0: ~5 months before submission
            "Sat Mar 01 2024 00:00:00 GMT+0000",   # R1: ~9 days before submission
            None,                                   # R2: missing
            None,                                   # R3: missing
        ],
        # ── Comments ─────────────────────────────────────────────────────────
        "comments": [
            "Interested in walk-in shower replacement",
            # Exact default template (two spaces after period)
            "Customer did not provide additional comments.  Please contact the customer to discuss the details of this project.",
            "",       # R2: empty
            None,     # R3: null
        ],
        # ── Google IDs ───────────────────────────────────────────────────────
        "google_ad_group_id":  [98765432.0, "55544433", None,  None],
        "google_adwords_id":   ["{adgroupid}", None,    None,  None],
        "google_creative_id":  [None,        77788899.0, None, None],
        "google_form_id":      [12345678.0,  None,      None,  None],
    }
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def sample_record_row0(sample_df):
    """
    Row 0 of sample_df converted to a CamelCase API record dict.
    Used by test_parity.py to compare transform_record vs run_feature_engineering.
    """
    row = sample_df.iloc[0]
    return {
        "AzureCreditFilterV20Debug":                       row["azure_credit_filter_v_20_debug"],
        "AzureCreditFilterV20TrestleCity":                 row["azure_credit_filter_v_20_trestle_city"],
        "AzureCreditFilterV20TrestleEmail":                row["azure_credit_filter_v_20_trestle_email"],
        "AzureCreditFilterV20TrestleFirstName":            row["azure_credit_filter_v_20_trestle_first_name"],
        "AzureCreditFilterV20TrestleLinkToPhoneStartDate": row["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
        "TrustedFormUserAgent":     row["trustedform_user_agent"],
        "TrustedFormLatitude":      row["trustedform_latitude"],
        "TrustedFormLongitude":     row["trustedform_longitude"],
        "TrustedFormPageUrl":       row["trustedform_page_url"],
        "TrustedFormTimeZone":      row["trustedform_time_zone"],
        "ZipCodesComLookupLatitude":  row["zip_codescom_lookup_latitude"],
        "ZipCodesComLookupLongitude": row["zip_codescom_lookup_longitude"],
        "SubmissionTimestamp":      row["submission_timestamp"],
        "State":                    row["state"],
        "Zip":                      row["zip"],
        "LpCity":                   row["lp_city"],
        "FirstName":                row["first_name"],
        "Email":                    row["email"],
        "Comments":                 row["comments"],
        # Google IDs keep snake_case (convert_google_ids looks for these exact keys)
        "google_ad_group_id":  row["google_ad_group_id"],
        "google_adwords_id":   row["google_adwords_id"],
        "google_creative_id":  row["google_creative_id"],
        "google_form_id":      row["google_form_id"],
    }


@pytest.fixture(scope="session")
def ref_module():
    """
    Imports new-feature-eng.py from the project root as a module.
    Returns None if the file cannot be loaded (e.g. missing ml deps).
    """
    script_path = ROOT / "new-feature-eng.py"
    if not script_path.exists():
        pytest.skip("new-feature-eng.py not found in project root")

    try:
        spec = importlib.util.spec_from_file_location("feature_engineering", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except ImportError as e:
        pytest.skip(f"Could not import new-feature-eng.py — missing dependency: {e}")
