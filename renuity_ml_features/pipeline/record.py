# renuity_ml_features/pipeline/record.py
"""
API team pipeline — single record processing using pure Python dicts.
Used for low-latency, real-time lead scoring.
Calls the SAME transformation functions as batch.py with mode="scalar".

API record keys use CamelCase (as received from the lead intake service).
"""

from typing import Any, Dict

from ..transformations.comments import compute_comment_features
from ..transformations.credit import compute_trestle_matches, extract_credit_scores
from ..transformations.datetime import compute_months_since_linked, compute_submission_hour
from ..transformations.geo import compute_distance_km, compute_timezone_match
from ..transformations.google_ids import convert_google_ids
from ..transformations.questions import map_questions
from ..transformations.text import extract_root_domain
from ..transformations.user_agent import parse_user_agent


def transform_record(
    record: Dict[str, Any],
    question_mapping: Dict[str, str],
) -> Dict[str, Any]:
    """
    Run all feature engineering on a single lead dict.
    Returns enriched dict with all derived fields added.

    Args:
        record:           raw lead dict with CamelCase keys
        question_mapping: maps question text → standardised field name

    Returns:
        enriched record dict
    """
    r = record.copy()

    # Credit scores + ZIP match + versium_creditrating
    r.update(extract_credit_scores(
        r.get("AzureCreditFilterV20Debug"),
        r.get("Zip"),
        mode="scalar",
    ))

    # Identity matches: city / email / first_name
    r.update(compute_trestle_matches(
        lp_city=r.get("LpCity"),
        email=r.get("Email"),
        first_name=r.get("FirstName"),
        trestle_city=r.get("AzureCreditFilterV20TrestleCity"),
        trestle_email=r.get("AzureCreditFilterV20TrestleEmail"),
        trestle_first_name=r.get("AzureCreditFilterV20TrestleFirstName"),
        mode="scalar",
    ))

    # User agent (12 fields)
    r.update(parse_user_agent(r.get("TrustedFormUserAgent"), mode="scalar"))

    # Distance
    r["distance_from_zip_centroid_km"] = compute_distance_km(
        r.get("TrustedFormLatitude"),
        r.get("TrustedFormLongitude"),
        r.get("ZipCodesComLookupLatitude"),
        r.get("ZipCodesComLookupLongitude"),
        mode="scalar",
    )

    # Timezone match (3 fields: timezone_match, is_non_us_timezone, zip_timezone)
    r.update(compute_timezone_match(
        r.get("TrustedFormTimeZone"),
        r.get("ZipCodesComLookupLatitude"),
        r.get("ZipCodesComLookupLongitude"),
        mode="scalar",
    ))

    # Submission local hour
    r["submission_local_hour"] = compute_submission_hour(
        r.get("SubmissionTimestamp"),
        r.get("State"),
        mode="scalar",
    )

    # Months since phone linked
    r["months_since_phone_linked"] = compute_months_since_linked(
        r.get("AzureCreditFilterV20TrestleLinkToPhoneStartDate"),
        r.get("SubmissionTimestamp"),
        mode="scalar",
    )

    # Root domain
    r["page_root_domain"] = extract_root_domain(
        r.get("TrustedFormPageUrl"), mode="scalar"
    )

    # Comment features
    r.update(compute_comment_features(r.get("Comments"), mode="scalar"))

    # Google ID normalisation
    r = convert_google_ids(r, mode="scalar")

    # Question mapping (API only — ML team has these fields directly in DataFrame)
    r.update(map_questions(r.get("SearchTerms"), question_mapping, mode="scalar"))

    return r
