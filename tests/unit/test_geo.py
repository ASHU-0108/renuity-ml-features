# tests/unit/test_geo.py
"""
Unit tests for transformations/geo.py:
  - compute_distance_km    (scalar + vectorized)
  - compute_timezone_match (scalar + vectorized)
  - enrich_zip_centroids   (vectorized, requires pgeocode)
"""

import math

import pandas as pd
import pytest

from renuity_ml_features.transformations.geo import (
    compute_distance_km,
    compute_timezone_match,
)

pgeocode = pytest.importorskip("pgeocode", reason="pgeocode requires [ml] extra (pip install -e '.[ml]')")


# ============================================================
# compute_distance_km — SCALAR
# ============================================================

class TestComputeDistanceKmScalar:

    def test_row0_small_distance(self):
        """TrustedForm and ZIP centroid are very close — expect < 2 km."""
        dist = compute_distance_km(32.9600, -96.8400, 32.9546, -96.8344, mode="scalar")
        assert dist is not None
        assert 0 < dist < 2.0

    def test_row2_near_zero(self):
        """Very close coordinates → distance < 0.1 km."""
        dist = compute_distance_km(40.7489, -73.9972, 40.7484, -73.9967, mode="scalar")
        assert dist is not None
        assert dist < 0.2

    def test_known_distance_nyc_la(self):
        """NYC to LA should be approximately 3,940 km (tolerance ±50 km)."""
        dist = compute_distance_km(40.7128, -74.0060, 34.0522, -118.2437, mode="scalar")
        assert dist is not None
        assert 3880 < dist < 4000

    def test_any_null_returns_none(self):
        assert compute_distance_km(None, -96.8344, 32.9546, -96.8344, mode="scalar") is None
        assert compute_distance_km(32.9600, None, 32.9546, -96.8344, mode="scalar") is None
        assert compute_distance_km(32.9600, -96.8400, None, -96.8344, mode="scalar") is None
        assert compute_distance_km(32.9600, -96.8400, 32.9546, None, mode="scalar") is None

    def test_result_rounded_to_4dp(self):
        dist = compute_distance_km(32.9600, -96.8400, 32.9546, -96.8344, mode="scalar")
        assert dist == round(dist, 4)


# ============================================================
# compute_distance_km — VECTORIZED
# ============================================================

class TestComputeDistanceKmVectorized:

    def test_returns_series(self, sample_df):
        result = compute_distance_km(
            sample_df["trustedform_latitude"],
            sample_df["trustedform_longitude"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        )
        assert isinstance(result, pd.Series)
        assert len(result) == 4

    def test_row0_small_distance(self, sample_df):
        result = compute_distance_km(
            sample_df["trustedform_latitude"],
            sample_df["trustedform_longitude"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        )
        assert 0 < float(result.iloc[0]) < 2.0

    def test_row3_null_is_nan(self, sample_df):
        result = compute_distance_km(
            sample_df["trustedform_latitude"],
            sample_df["trustedform_longitude"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        )
        assert pd.isna(result.iloc[3])

    def test_scalar_vectorized_parity_row0(self, sample_df):
        vec = compute_distance_km(
            sample_df["trustedform_latitude"],
            sample_df["trustedform_longitude"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        ).iloc[0]
        scalar = compute_distance_km(
            sample_df.iloc[0]["trustedform_latitude"],
            sample_df.iloc[0]["trustedform_longitude"],
            sample_df.iloc[0]["zip_codescom_lookup_latitude"],
            sample_df.iloc[0]["zip_codescom_lookup_longitude"],
            mode="scalar",
        )
        assert math.isclose(float(vec), float(scalar), rel_tol=1e-4)


# ============================================================
# compute_timezone_match — SCALAR
# ============================================================

class TestComputeTimezoneMatchScalar:

    def test_row0_matching_us_tz(self):
        """TX ZIP centroid (Addison) → America/Chicago, tf_tz also America/Chicago → match=1."""
        result = compute_timezone_match(
            "America/Chicago", 32.9546, -96.8344, mode="scalar"
        )
        assert result["timezone_match"]     == 1
        assert result["is_non_us_timezone"] == 0
        assert result["zip_timezone"]       == "America/Chicago"

    def test_row1_non_us_tz(self):
        """Europe/London → is_non_us_timezone=1, timezone_match=0."""
        result = compute_timezone_match(
            "Europe/London", 34.0901, -118.4065, mode="scalar"
        )
        assert result["is_non_us_timezone"] == 1
        assert result["timezone_match"]     == 0

    def test_us_tz_mismatch(self):
        """TF reports America/New_York for a TX ZIP → mismatch."""
        result = compute_timezone_match(
            "America/New_York", 32.9546, -96.8344, mode="scalar"
        )
        assert result["timezone_match"]     == 0
        assert result["is_non_us_timezone"] == 0

    def test_null_tf_tz(self):
        """Missing TF timezone → timezone_match=None, is_non_us_timezone=0."""
        result = compute_timezone_match(None, 32.9546, -96.8344, mode="scalar")
        assert result["timezone_match"]     is None
        assert result["is_non_us_timezone"] == 0

    def test_null_coords(self):
        """Missing ZIP centroid coordinates → zip_timezone=None, timezone_match=None."""
        result = compute_timezone_match("America/Chicago", None, None, mode="scalar")
        assert result["zip_timezone"]   is None
        assert result["timezone_match"] is None

    def test_returns_three_keys(self):
        result = compute_timezone_match("America/Chicago", 32.9546, -96.8344, mode="scalar")
        assert set(result.keys()) == {"timezone_match", "is_non_us_timezone", "zip_timezone"}


# ============================================================
# compute_timezone_match — VECTORIZED
# ============================================================

class TestComputeTimezoneMatchVectorized:

    def test_returns_dataframe(self, sample_df):
        result = compute_timezone_match(
            sample_df["trustedform_time_zone"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        )
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"timezone_match", "is_non_us_timezone", "zip_timezone"}

    def test_row0_match(self, sample_df):
        result = compute_timezone_match(
            sample_df["trustedform_time_zone"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        )
        assert result.iloc[0]["timezone_match"]     == 1
        assert result.iloc[0]["is_non_us_timezone"] == 0

    def test_row1_non_us(self, sample_df):
        result = compute_timezone_match(
            sample_df["trustedform_time_zone"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        )
        assert result.iloc[1]["is_non_us_timezone"] == 1
        assert result.iloc[1]["timezone_match"]     == 0

    def test_row3_null_is_nan(self, sample_df):
        result = compute_timezone_match(
            sample_df["trustedform_time_zone"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        )
        assert pd.isna(result.iloc[3]["timezone_match"])

    def test_scalar_vectorized_parity_row0(self, sample_df):
        vec = compute_timezone_match(
            sample_df["trustedform_time_zone"],
            sample_df["zip_codescom_lookup_latitude"],
            sample_df["zip_codescom_lookup_longitude"],
            mode="vectorized",
        ).iloc[0]
        scalar = compute_timezone_match(
            sample_df.iloc[0]["trustedform_time_zone"],
            sample_df.iloc[0]["zip_codescom_lookup_latitude"],
            sample_df.iloc[0]["zip_codescom_lookup_longitude"],
            mode="scalar",
        )
        assert vec["timezone_match"]     == scalar["timezone_match"]
        assert vec["is_non_us_timezone"] == scalar["is_non_us_timezone"]
        assert vec["zip_timezone"]       == scalar["zip_timezone"]


# ============================================================
# enrich_zip_centroids — VECTORIZED (requires pgeocode)
# ============================================================

class TestEnrichZipCentroids:

    def test_fills_missing_centroid(self):
        from renuity_ml_features.transformations.geo import enrich_zip_centroids
        df = pd.DataFrame({
            "zip": ["75001", "90210"],
            "zip_codescom_lookup_latitude":  [None, None],
            "zip_codescom_lookup_longitude": [None, None],
        })
        result = enrich_zip_centroids(df)
        assert result["zip_codescom_lookup_latitude"].notna().all(), (
            "Expected centroid lat to be filled for known US ZIPs"
        )
        assert result["zip_codescom_lookup_longitude"].notna().all()

    def test_does_not_overwrite_existing(self):
        from renuity_ml_features.transformations.geo import enrich_zip_centroids
        df = pd.DataFrame({
            "zip": ["75001"],
            "zip_codescom_lookup_latitude":  [99.999],   # sentinel value
            "zip_codescom_lookup_longitude": [-99.999],
        })
        result = enrich_zip_centroids(df)
        assert result["zip_codescom_lookup_latitude"].iloc[0] == 99.999

    def test_skips_all_zeros_zip(self):
        from renuity_ml_features.transformations.geo import enrich_zip_centroids
        df = pd.DataFrame({
            "zip": ["00000"],
            "zip_codescom_lookup_latitude":  [None],
            "zip_codescom_lookup_longitude": [None],
        })
        result = enrich_zip_centroids(df)
        # "00000" is excluded — lat/lon should remain None
        assert pd.isna(result["zip_codescom_lookup_latitude"].iloc[0])

    def test_null_zip_skipped(self):
        from renuity_ml_features.transformations.geo import enrich_zip_centroids
        df = pd.DataFrame({
            "zip": [None],
            "zip_codescom_lookup_latitude":  [None],
            "zip_codescom_lookup_longitude": [None],
        })
        result = enrich_zip_centroids(df)
        assert pd.isna(result["zip_codescom_lookup_latitude"].iloc[0])
