# tests/unit/test_credit.py
"""
Unit tests for transformations/credit.py:
  - extract_credit_scores   (scalar + vectorized)
  - compute_trestle_matches (scalar + vectorized)
"""

import math

import pandas as pd
import pytest

from renuity_ml_features.transformations.credit import (
    compute_trestle_matches,
    extract_credit_scores,
)


# ============================================================
# extract_credit_scores — SCALAR
# ============================================================

class TestExtractCreditScoresScalar:

    def test_all_fields_present(self):
        debug = "zp:75001 -exp:720 -ver680"
        result = extract_credit_scores(debug, "75001", mode="scalar")
        assert result["experian_creditscore"] == 720
        assert result["versium_creditscore"]  == 680
        assert result["versium_creditrating"] == 680  # snapshot before backfill
        assert result["zip_match"]            == 1

    def test_zip_match_mismatch(self):
        debug = "zp:75001 -exp:720 -ver680"
        result = extract_credit_scores(debug, "90210", mode="scalar")
        assert result["zip_match"] == 0

    def test_zip_plus4_in_debug(self):
        """ZIP+4 in debug string should be normalised to 5-digit before comparison."""
        debug = "zp:75001-3344 -exp:700 -ver600"
        result = extract_credit_scores(debug, "75001", mode="scalar")
        assert result["zip_match"] == 1

    def test_leading_zero_zip(self):
        """Form ZIP '7001' (leading zero dropped) should match debug 'zp:07001'."""
        debug = "zp:07001 -exp:700 -ver600"
        result = extract_credit_scores(debug, "7001", mode="scalar")
        assert result["zip_match"] == 1

    def test_only_experian(self):
        debug = "zp:75001 -exp:650"
        result = extract_credit_scores(debug, "75001", mode="scalar")
        assert result["experian_creditscore"] == 650
        assert result["versium_creditscore"]  is None
        assert result["versium_creditrating"] is None

    def test_none_debug(self):
        result = extract_credit_scores(None, "75001", mode="scalar")
        assert result["experian_creditscore"] is None
        assert result["versium_creditscore"]  is None
        assert result["zip_match"]            is None

    def test_none_zip(self):
        """zip_match should be None when form ZIP is missing."""
        debug = "zp:75001 -exp:700 -ver600"
        result = extract_credit_scores(debug, None, mode="scalar")
        assert result["zip_match"] is None
        assert result["experian_creditscore"] == 700


# ============================================================
# extract_credit_scores — VECTORIZED
# ============================================================

class TestExtractCreditScoresVectorized:

    def test_returns_dataframe(self, sample_df):
        result = extract_credit_scores(
            sample_df["azure_credit_filter_v_20_debug"],
            sample_df["zip"],
            mode="vectorized",
        )
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {
            "experian_creditscore", "versium_creditscore",
            "versium_creditrating", "zip_match",
        }

    def test_row0_scores(self, sample_df):
        result = extract_credit_scores(
            sample_df["azure_credit_filter_v_20_debug"],
            sample_df["zip"],
            mode="vectorized",
        )
        assert result.iloc[0]["experian_creditscore"] == 720
        assert result.iloc[0]["versium_creditscore"]  == 680
        assert result.iloc[0]["versium_creditrating"] == 680
        assert result.iloc[0]["zip_match"]            == 1

    def test_null_row_produces_nan(self, sample_df):
        result = extract_credit_scores(
            sample_df["azure_credit_filter_v_20_debug"],
            sample_df["zip"],
            mode="vectorized",
        )
        assert pd.isna(result.iloc[3]["experian_creditscore"])
        assert pd.isna(result.iloc[3]["zip_match"])

    def test_credit_score_dtype(self, sample_df):
        result = extract_credit_scores(
            sample_df["azure_credit_filter_v_20_debug"],
            sample_df["zip"],
            mode="vectorized",
        )
        assert str(result["experian_creditscore"].dtype) == "Int64"
        assert str(result["versium_creditscore"].dtype)  == "Int64"

    def test_versium_creditrating_equals_raw_versium(self, sample_df):
        result = extract_credit_scores(
            sample_df["azure_credit_filter_v_20_debug"],
            sample_df["zip"],
            mode="vectorized",
        )
        pd.testing.assert_series_equal(
            result["versium_creditscore"],
            result["versium_creditrating"],
            check_names=False,
        )


# ============================================================
# compute_trestle_matches — SCALAR
# ============================================================

class TestComputeTrestleMatchesScalar:

    def test_all_match(self):
        result = compute_trestle_matches(
            lp_city="Austin", email="a@b.com", first_name="John",
            trestle_city="austin", trestle_email="A@B.COM", trestle_first_name="JOHN",
            mode="scalar",
        )
        assert result["city_match"]       == 1
        assert result["email_match"]      == 1
        assert result["first_name_match"] == 1

    def test_city_mismatch(self):
        result = compute_trestle_matches(
            lp_city="Los Angeles", email="a@b.com", first_name="John",
            trestle_city="Beverly Hills", trestle_email="a@b.com", trestle_first_name="John",
            mode="scalar",
        )
        assert result["city_match"]  == 0
        assert result["email_match"] == 1

    def test_missing_one_side_returns_none(self):
        """Either side missing → None (not 0)."""
        result = compute_trestle_matches(
            lp_city=None, email="a@b.com", first_name="John",
            trestle_city="Austin", trestle_email="a@b.com", trestle_first_name="John",
            mode="scalar",
        )
        assert result["city_match"] is None
        assert result["email_match"] == 1

    def test_both_missing_returns_none(self):
        result = compute_trestle_matches(
            lp_city=None, email=None, first_name=None,
            trestle_city=None, trestle_email=None, trestle_first_name=None,
            mode="scalar",
        )
        assert result["city_match"]       is None
        assert result["email_match"]      is None
        assert result["first_name_match"] is None

    def test_empty_string_side_returns_none(self):
        result = compute_trestle_matches(
            lp_city="", email="a@b.com", first_name="John",
            trestle_city="Austin", trestle_email="a@b.com", trestle_first_name="John",
            mode="scalar",
        )
        assert result["city_match"] is None


# ============================================================
# compute_trestle_matches — VECTORIZED
# ============================================================

class TestComputeTrestleMatchesVectorized:

    def test_returns_dataframe(self, sample_df):
        result = compute_trestle_matches(
            lp_city=sample_df["lp_city"],
            email=sample_df["email"],
            first_name=sample_df["first_name"],
            trestle_city=sample_df["azure_credit_filter_v_20_trestle_city"],
            trestle_email=sample_df["azure_credit_filter_v_20_trestle_email"],
            trestle_first_name=sample_df["azure_credit_filter_v_20_trestle_first_name"],
            mode="vectorized",
        )
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"city_match", "email_match", "first_name_match"}

    def test_row0_all_match(self, sample_df):
        result = compute_trestle_matches(
            lp_city=sample_df["lp_city"],
            email=sample_df["email"],
            first_name=sample_df["first_name"],
            trestle_city=sample_df["azure_credit_filter_v_20_trestle_city"],
            trestle_email=sample_df["azure_credit_filter_v_20_trestle_email"],
            trestle_first_name=sample_df["azure_credit_filter_v_20_trestle_first_name"],
            mode="vectorized",
        )
        assert result.iloc[0]["city_match"]       == 1
        assert result.iloc[0]["email_match"]      == 1
        assert result.iloc[0]["first_name_match"] == 1

    def test_row1_city_mismatch(self, sample_df):
        """Row 1: lp_city='Los Angeles' vs trestle_city='Beverly Hills' → mismatch."""
        result = compute_trestle_matches(
            lp_city=sample_df["lp_city"],
            email=sample_df["email"],
            first_name=sample_df["first_name"],
            trestle_city=sample_df["azure_credit_filter_v_20_trestle_city"],
            trestle_email=sample_df["azure_credit_filter_v_20_trestle_email"],
            trestle_first_name=sample_df["azure_credit_filter_v_20_trestle_first_name"],
            mode="vectorized",
        )
        assert result.iloc[1]["city_match"]  == 0
        assert result.iloc[1]["email_match"] == 1

    def test_row3_all_nan(self, sample_df):
        """Null row → NaN for all match columns."""
        result = compute_trestle_matches(
            lp_city=sample_df["lp_city"],
            email=sample_df["email"],
            first_name=sample_df["first_name"],
            trestle_city=sample_df["azure_credit_filter_v_20_trestle_city"],
            trestle_email=sample_df["azure_credit_filter_v_20_trestle_email"],
            trestle_first_name=sample_df["azure_credit_filter_v_20_trestle_first_name"],
            mode="vectorized",
        )
        assert pd.isna(result.iloc[3]["city_match"])
        assert pd.isna(result.iloc[3]["email_match"])
        assert pd.isna(result.iloc[3]["first_name_match"])
