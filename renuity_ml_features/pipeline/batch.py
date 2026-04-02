# renuity_ml_features/pipeline/batch.py
"""
ML team pipeline — batch processing using pandas DataFrames.
Calls pandas-only transformation functions directly (no mode param).

Expected DataFrame column names match contracts/schema.py INPUT_FIELDS.
"""

import pandas as pd

from ..contracts.schema import OUTPUT_FIELDS
from ..transformations.comments import compute_comment_features
from ..transformations.credit import compute_trestle_matches, extract_credit_scores
from ..transformations.datetime import compute_months_since_linked, compute_submission_hour
from ..transformations.geo import compute_distance_km, compute_timezone_match, enrich_zip_centroids
from ..transformations.google_ids import convert_google_ids
from ..transformations.text import extract_root_domain
from ..transformations.user_agent import parse_user_agent


def transform_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all feature engineering on a DataFrame.

    Pre-step fills missing ZIP centroids before any geo features run.

    Args:
        df: DataFrame with columns matching INPUT_FIELDS in contracts/schema.py

    Returns:
        df with all OUTPUT_FIELDS columns added
    """
    df = df.copy()

    # ── Pre-step: fill missing ZIP centroids via pgeocode ──────────────────
    df = enrich_zip_centroids(df)

    # Drop any pre-existing output columns to prevent duplicates after concat
    existing_out = [c for c in OUTPUT_FIELDS if c in df.columns]
    if existing_out:
        df = df.drop(columns=existing_out)

    # ── Features that return DataFrames — collect for a single concat ──────
    frames = [df]

    frames.append(extract_credit_scores(
        df["azure_credit_filter_v_20_debug"],
        df["zip"],
    ))

    frames.append(compute_trestle_matches(
        lp_city=df["lp_city"],
        email=df["email"],
        first_name=df["first_name"],
        trestle_city=df["azure_credit_filter_v_20_trestle_city"],
        trestle_email=df["azure_credit_filter_v_20_trestle_email"],
        trestle_first_name=df["azure_credit_filter_v_20_trestle_first_name"],
    ))

    frames.append(parse_user_agent(df["trustedform_user_agent"]))

    frames.append(compute_comment_features(df["comments"]))

    frames.append(compute_timezone_match(
        df["trustedform_time_zone"],
        df["zip_codescom_lookup_latitude"],
        df["zip_codescom_lookup_longitude"],
    ))

    # Single concat — more memory efficient than repeated assignment
    df = pd.concat(frames, axis=1)

    # ── Single-column assignments ──────────────────────────────────────────
    df["submission_local_hour"] = compute_submission_hour(
        df["submission_timestamp"],
        df["state"],
    )

    df["months_since_phone_linked"] = compute_months_since_linked(
        df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
        df["submission_timestamp"],
    )

    df["distance_from_zip_centroid_km"] = compute_distance_km(
        df["trustedform_latitude"],
        df["trustedform_longitude"],
        df["zip_codescom_lookup_latitude"],
        df["zip_codescom_lookup_longitude"],
    )

    df["page_root_domain"] = extract_root_domain(df["trustedform_page_url"])

    df = convert_google_ids(df)

    return df
