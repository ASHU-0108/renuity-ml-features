# tests/unit/test_datetime.py
"""
Unit tests for transformations/datetime.py:
  - compute_submission_hour     (scalar + vectorized)
  - compute_months_since_linked (scalar + vectorized)
"""

import math

import pandas as pd
import pytest

from renuity_ml_features.transformations.datetime import (
    compute_months_since_linked,
    compute_submission_hour,
)


# ============================================================
# compute_submission_hour — SCALAR
# ============================================================

class TestComputeSubmissionHourScalar:

    def test_iso8601_utc_tx(self):
        """2024-06-15T20:00Z → TX (America/Chicago, CDT=UTC-5) → hour 15."""
        assert compute_submission_hour("2024-06-15T20:00:00Z", "TX", mode="scalar") == 15

    def test_iso8601_utc_ca(self):
        """2024-03-10T18:30Z → CA (America/Los_Angeles, PDT=UTC-7 post-DST) → hour 11."""
        assert compute_submission_hour("2024-03-10T18:30:00Z", "CA", mode="scalar") == 11

    def test_date_only_yyyymmdd_returns_minus1(self):
        """YYYY-MM-DD bare → no time component → return -1."""
        assert compute_submission_hour("2024-01-20", "NY", mode="scalar") == -1

    def test_date_only_ddmmyyyy_returns_minus1(self):
        """DD-MM-YYYY → date-only → -1."""
        assert compute_submission_hour("20-01-2024", "TX", mode="scalar") == -1

    def test_none_timestamp_returns_none(self):
        assert compute_submission_hour(None, "TX", mode="scalar") is None

    def test_none_state_returns_none(self):
        assert compute_submission_hour("2024-06-15T20:00:00Z", None, mode="scalar") is None

    def test_unknown_state_returns_none(self):
        assert compute_submission_hour("2024-06-15T20:00:00Z", "ZZ", mode="scalar") is None

    def test_uppercase_state_key(self):
        """State keys in constants are uppercase — both cases should work."""
        h_upper = compute_submission_hour("2024-06-15T20:00:00Z", "TX", mode="scalar")
        h_lower = compute_submission_hour("2024-06-15T20:00:00Z", "tx", mode="scalar")
        assert h_upper == h_lower == 15

    def test_result_is_valid_hour(self):
        h = compute_submission_hour("2024-06-15T20:00:00Z", "TX", mode="scalar")
        assert isinstance(h, int)
        assert 0 <= h <= 23


# ============================================================
# compute_submission_hour — VECTORIZED
# ============================================================

class TestComputeSubmissionHourVectorized:

    def test_returns_int64_series(self, sample_df):
        result = compute_submission_hour(
            sample_df["submission_timestamp"], sample_df["state"], mode="vectorized"
        )
        assert isinstance(result, pd.Series)
        assert str(result.dtype) == "Int64"

    def test_row0_hour(self, sample_df):
        result = compute_submission_hour(
            sample_df["submission_timestamp"], sample_df["state"], mode="vectorized"
        )
        assert result.iloc[0] == 15

    def test_row1_hour(self, sample_df):
        result = compute_submission_hour(
            sample_df["submission_timestamp"], sample_df["state"], mode="vectorized"
        )
        assert result.iloc[1] == 11

    def test_row2_date_only_minus1(self, sample_df):
        result = compute_submission_hour(
            sample_df["submission_timestamp"], sample_df["state"], mode="vectorized"
        )
        assert result.iloc[2] == -1

    def test_row3_null_is_na(self, sample_df):
        result = compute_submission_hour(
            sample_df["submission_timestamp"], sample_df["state"], mode="vectorized"
        )
        assert pd.isna(result.iloc[3])

    def test_scalar_vectorized_parity_row0(self, sample_df):
        """Single-row Series should give same result as scalar mode."""
        row = sample_df.iloc[[0]]
        vec = compute_submission_hour(
            row["submission_timestamp"], row["state"], mode="vectorized"
        ).iloc[0]
        scalar = compute_submission_hour(
            sample_df.iloc[0]["submission_timestamp"],
            sample_df.iloc[0]["state"],
            mode="scalar",
        )
        assert vec == scalar


# ============================================================
# compute_months_since_linked — SCALAR
# ============================================================

class TestComputeMonthsSinceLinkedScalar:

    # Row 0: submission="2024-06-15T20:00:00Z", phone="Mon Jan 15 2024 10:00:00 GMT+0000"
    # Diff ≈ 152.4 days → ≈ 5.01 months
    def test_row0_approx_5_months(self):
        result = compute_months_since_linked(
            "Mon Jan 15 2024 10:00:00 GMT+0000",
            "2024-06-15T20:00:00Z",
            mode="scalar",
        )
        assert result is not None
        assert 4.8 <= result <= 5.3, f"Expected ~5.0 months, got {result}"

    # Row 1: submission="2024-03-10T18:30:00Z", phone="Sat Mar 01 2024 00:00:00 GMT+0000"
    # Diff ≈ 9.77 days → ≈ 0.32 months
    def test_row1_approx_point3_months(self):
        result = compute_months_since_linked(
            "Sat Mar 01 2024 00:00:00 GMT+0000",
            "2024-03-10T18:30:00Z",
            mode="scalar",
        )
        assert result is not None
        assert 0.1 <= result <= 0.5, f"Expected ~0.32 months, got {result}"

    def test_negative_diff_returns_none(self):
        """Phone linked after submission → None (bad data)."""
        result = compute_months_since_linked(
            "Mon Jan 15 2025 10:00:00 GMT+0000",  # future phone link
            "2024-06-15T20:00:00Z",
            mode="scalar",
        )
        assert result is None

    def test_none_link_date_returns_none(self):
        assert compute_months_since_linked(None, "2024-06-15T20:00:00Z", mode="scalar") is None

    def test_none_submission_returns_none(self):
        assert compute_months_since_linked("Mon Jan 15 2024 10:00:00 GMT+0000", None, mode="scalar") is None

    def test_result_is_rounded_to_2dp(self):
        result = compute_months_since_linked(
            "Mon Jan 15 2024 10:00:00 GMT+0000",
            "2024-06-15T20:00:00Z",
            mode="scalar",
        )
        # 2 decimal places → str representation has at most 2 decimal digits
        assert result == round(result, 2)


# ============================================================
# compute_months_since_linked — VECTORIZED
# ============================================================

class TestComputeMonthsSinceLinkedVectorized:

    def test_returns_series(self, sample_df):
        result = compute_months_since_linked(
            sample_df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
            sample_df["submission_timestamp"],
            mode="vectorized",
        )
        assert isinstance(result, pd.Series)

    def test_row0_approx_5_months(self, sample_df):
        result = compute_months_since_linked(
            sample_df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
            sample_df["submission_timestamp"],
            mode="vectorized",
        )
        assert 4.8 <= float(result.iloc[0]) <= 5.3

    def test_row1_approx_point3_months(self, sample_df):
        result = compute_months_since_linked(
            sample_df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
            sample_df["submission_timestamp"],
            mode="vectorized",
        )
        assert 0.1 <= float(result.iloc[1]) <= 0.5

    def test_row2_null_phone_date_is_nan(self, sample_df):
        result = compute_months_since_linked(
            sample_df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
            sample_df["submission_timestamp"],
            mode="vectorized",
        )
        assert pd.isna(result.iloc[2])

    def test_row3_null_submission_is_nan(self, sample_df):
        result = compute_months_since_linked(
            sample_df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
            sample_df["submission_timestamp"],
            mode="vectorized",
        )
        assert pd.isna(result.iloc[3])

    def test_scalar_vectorized_parity_row0(self, sample_df):
        vec = compute_months_since_linked(
            sample_df["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
            sample_df["submission_timestamp"],
            mode="vectorized",
        ).iloc[0]
        scalar = compute_months_since_linked(
            sample_df.iloc[0]["azure_credit_filter_v_20_trestle_link_to_phone_start_date"],
            sample_df.iloc[0]["submission_timestamp"],
            mode="scalar",
        )
        assert math.isclose(float(vec), float(scalar), rel_tol=0.01)
