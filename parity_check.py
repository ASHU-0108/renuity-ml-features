"""
parity_check.py
───────────────
Verifies that transform_batch (ML) and transform_record (API) produce
identical outputs on the same input data, and reports computation time.

Usage:
    pip install -e ".[ml]"
    python parity_check.py
"""

import math
import time

import pandas as pd

# ── Sample data (same as tests/conftest.py) ──────────────────────────────────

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

SAMPLE_DF = pd.DataFrame({
    "submission_timestamp": [
        "2024-06-15T20:00:00Z",
        "2024-03-10T18:30:00Z",
        "2024-01-20",
        None,
    ],
    "state":    ["TX", "CA", "NY", None],
    "zip":      ["75001", "90210", "10001", None],
    "lp_city":  ["Addison", "Los Angeles", "New York", None],
    "zip_codescom_lookup_latitude":  [32.9546,  34.0901,  40.7484,  None],
    "zip_codescom_lookup_longitude": [-96.8344, -118.4065, -73.9967, None],
    "trustedform_latitude":  [32.9600,  34.0500,  40.7489,  None],
    "trustedform_longitude": [-96.8400, -118.2500, -73.9972, None],
    "trustedform_time_zone": [
        "America/Chicago", "Europe/London", "America/New_York", None,
    ],
    "trustedform_page_url": [
        "https://www.kohlersafeshowers.com/lp-general",
        "https://bath-fitter.com/en-us/locations/california",
        "https://www.rebaath.com/get-started?utm_source=google",
        None,
    ],
    "trustedform_user_agent": [UA_FACEBOOK_IPHONE, UA_CHROME_WINDOWS, UA_INSTAGRAM_SAMSUNG, None],
    "first_name": ["Maria",  "James",  "Patricia", None],
    "email": [
        "maria.garcia@gmail.com",
        "james.smith@yahoo.com",
        "patricia.jones@hotmail.com",
        None,
    ],
    "azure_credit_filter_v_20_debug": [
        "zp:75001 ct:Addison em:maria.garcia@gmail.com fn:Maria -exp:720 -ver680",
        "zp:90210 ct:Beverly Hills em:james.smith@yahoo.com fn:James -exp:640 -ver590",
        "zp:10001 ct:New York em:patricia.jones@hotmail.com fn:Patricia -exp:710 -ver650",
        None,
    ],
    "azure_credit_filter_v_20_trestle_city":       ["Addison",      "Beverly Hills", "New York",  None],
    "azure_credit_filter_v_20_trestle_email":      ["maria.garcia@gmail.com", "james.smith@yahoo.com", "patricia.jones@hotmail.com", None],
    "azure_credit_filter_v_20_trestle_first_name": ["Maria",        "James",         "Patricia",  None],
    "azure_credit_filter_v_20_trestle_link_to_phone_start_date": [
        "Mon Jan 15 2024 10:00:00 GMT+0000",
        "Sat Mar 01 2024 00:00:00 GMT+0000",
        None,
        None,
    ],
    "comments": [
        "Interested in walk-in shower replacement",
        "Customer did not provide additional comments.  Please contact the customer to discuss the details of this project.",
        "",
        None,
    ],
    "google_ad_group_id":  [98765432.0, "55544433", None,  None],
    "google_adwords_id":   ["{adgroupid}", None,    None,  None],
    "google_creative_id":  [None,        77788899.0, None, None],
    "google_form_id":      [12345678.0,  None,      None,  None],
})

# CamelCase API record for Row 0
SAMPLE_RECORD_ROW0 = {
    "AzureCreditFilterV20Debug":                       SAMPLE_DF.iloc[0]["azure_credit_filter_v_20_debug"],
    "AzureCreditFilterV20TrestleCity":                 SAMPLE_DF.iloc[0]["azure_credit_filter_v_20_trestle_city"],
    "AzureCreditFilterV20TrestleEmail":                SAMPLE_DF.iloc[0]["azure_credit_filter_v_20_trestle_email"],
    "AzureCreditFilterV20TrestleFirstName":            SAMPLE_DF.iloc[0]["azure_credit_filter_v_20_trestle_first_name"],
    "AzureCreditFilterV20TrestleLinkToPhoneStartDate": SAMPLE_DF.iloc[0]["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
    "TrustedFormUserAgent":      SAMPLE_DF.iloc[0]["trustedform_user_agent"],
    "TrustedFormLatitude":       SAMPLE_DF.iloc[0]["trustedform_latitude"],
    "TrustedFormLongitude":      SAMPLE_DF.iloc[0]["trustedform_longitude"],
    "TrustedFormPageUrl":        SAMPLE_DF.iloc[0]["trustedform_page_url"],
    "TrustedFormTimeZone":       SAMPLE_DF.iloc[0]["trustedform_time_zone"],
    "ZipCodesComLookupLatitude":  SAMPLE_DF.iloc[0]["zip_codescom_lookup_latitude"],
    "ZipCodesComLookupLongitude": SAMPLE_DF.iloc[0]["zip_codescom_lookup_longitude"],
    "SubmissionTimestamp":       SAMPLE_DF.iloc[0]["submission_timestamp"],
    "State":                     SAMPLE_DF.iloc[0]["state"],
    "Zip":                       SAMPLE_DF.iloc[0]["zip"],
    "LpCity":                    SAMPLE_DF.iloc[0]["lp_city"],
    "FirstName":                 SAMPLE_DF.iloc[0]["first_name"],
    "Email":                     SAMPLE_DF.iloc[0]["email"],
    "Comments":                  SAMPLE_DF.iloc[0]["comments"],
    "google_ad_group_id":  SAMPLE_DF.iloc[0]["google_ad_group_id"],
    "google_adwords_id":   SAMPLE_DF.iloc[0]["google_adwords_id"],
    "google_creative_id":  SAMPLE_DF.iloc[0]["google_creative_id"],
    "google_form_id":      SAMPLE_DF.iloc[0]["google_form_id"],
}

# Columns to compare (present in both batch output and record output)
COMPARE_COLS = [
    "submission_local_hour", "zip_match", "city_match", "email_match",
    "first_name_match", "months_since_phone_linked", "distance_from_zip_centroid_km",
    "page_root_domain", "timezone_match", "is_non_us_timezone", "zip_timezone",
    "device_type", "os_name", "os_version", "device_model", "app_source",
    "is_in_app_browser", "is_facebook", "is_instagram", "is_webview",
    "browser_name", "browser_version", "browser_language",
    "commentlength", "commentpresent",
    "experian_creditscore", "versium_creditscore", "versium_creditrating",
]

FLOAT_COLS = {"months_since_phone_linked", "distance_from_zip_centroid_km"}


def _null(v):
    if v is None:
        return True
    try:
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def _equal(a, b, col):
    if _null(a) and _null(b):
        return True
    if _null(a) != _null(b):
        return False
    if col in FLOAT_COLS:
        return math.isclose(float(a), float(b), rel_tol=0.02, abs_tol=0.01)
    try:
        return float(a) == float(b)
    except (ValueError, TypeError):
        pass
    return str(a).strip() == str(b).strip()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    from renuity_ml_features.pipeline.batch import transform_batch
    from renuity_ml_features.pipeline.record import transform_record

    print("=" * 60)
    print("PARITY CHECK - transform_batch vs transform_record")
    print("=" * 60)

    # ── ML batch (warm up singleton on first call) ────────────────────────
    t0 = time.perf_counter()
    batch_out = transform_batch(SAMPLE_DF.copy())
    batch_ms = (time.perf_counter() - t0) * 1000
    print(f"\nML  batch  (4 rows, cold) : {batch_ms:.1f} ms")

    # ── API record — cold start ───────────────────────────────────────────
    t0 = time.perf_counter()
    record_out = transform_record(SAMPLE_RECORD_ROW0.copy(), question_mapping={})
    api_cold_ms = (time.perf_counter() - t0) * 1000
    print(f"API record (row 0, cold)  : {api_cold_ms:.1f} ms")

    # ── API record — warm (singletons already loaded) ─────────────────────
    N = 200
    t0 = time.perf_counter()
    for _ in range(N):
        transform_record(SAMPLE_RECORD_ROW0.copy(), question_mapping={})
    api_warm_ms = (time.perf_counter() - t0) * 1000 / N
    print(f"API record (warm avg x{N}) : {api_warm_ms:.2f} ms/call")

    # ── Parity check: batch row 0 vs record ──────────────────────────────
    print("\n" + "-" * 60)
    print("PARITY: batch row 0  vs  transform_record")
    print("-" * 60)

    failures = []
    for col in COMPARE_COLS:
        batch_val  = batch_out.iloc[0].get(col) if col in batch_out.columns else "MISSING"
        record_val = record_out.get(col, "MISSING")

        if batch_val == "MISSING" or record_val == "MISSING":
            failures.append((col, batch_val, record_val, "MISSING IN OUTPUT"))
            continue

        if not _equal(batch_val, record_val, col):
            failures.append((col, batch_val, record_val, "VALUE MISMATCH"))

    if failures:
        print(f"\n  FAIL - {len(failures)} mismatch(es):\n")
        for col, bv, rv, reason in failures:
            print(f"  [{reason}] {col}")
            print(f"    batch  : {bv!r}")
            print(f"    record : {rv!r}")
    else:
        print(f"\n  PASS - all {len(COMPARE_COLS)} columns match")

    # ── Print row 0 values for inspection ────────────────────────────────
    print("\n" + "-" * 60)
    print("ROW 0 OUTPUT VALUES")
    print("-" * 60)
    for col in COMPARE_COLS:
        bv = batch_out.iloc[0].get(col, "N/A") if col in batch_out.columns else "N/A"
        rv = record_out.get(col, "N/A")
        status = "OK" if _equal(bv, rv, col) else "MISMATCH"
        print(f"  [{status}] {col:<35} batch={bv!r}  api={rv!r}")


if __name__ == "__main__":
    main()
