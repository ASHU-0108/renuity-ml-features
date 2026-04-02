# tests/unit/test_google_ids.py
"""Unit tests for transformations/google_ids.py."""

import math

import pandas as pd
import pytest

from renuity_ml_features.transformations.google_ids import (
    GOOGLE_ID_COLUMNS,
    convert_google_id_value,
    convert_google_ids,
)


class TestConvertGoogleIdValue:

    def test_float_to_string(self):
        assert convert_google_id_value(98765432.0) == "98765432"

    def test_int_to_string(self):
        assert convert_google_id_value(123456) == "123456"

    def test_template_string_preserved(self):
        assert convert_google_id_value("{adgroupid}") == "{adgroupid}"

    def test_numeric_string_without_decimal(self):
        assert convert_google_id_value("55544433") == "55544433"

    def test_none_returns_none(self):
        assert convert_google_id_value(None) is None

    def test_nan_returns_none(self):
        assert convert_google_id_value(float("nan")) is None

    def test_empty_string_returns_none(self):
        assert convert_google_id_value("") is None

    def test_removes_dot_zero_artifact(self):
        """12345678.0 (pandas float from CSV) should become '12345678', not '12345678.0'."""
        result = convert_google_id_value(12345678.0)
        assert result == "12345678"
        assert "." not in result


class TestConvertGoogleIdsScalar:

    def test_dict_float_fields_converted(self):
        record = {
            "google_ad_group_id":  98765432.0,
            "google_adwords_id":   "{adgroupid}",
            "google_creative_id":  None,
            "google_form_id":      12345678.0,
            "other_field":         "unchanged",
        }
        result = convert_google_ids(record, mode="scalar")
        assert result["google_ad_group_id"] == "98765432"
        assert result["google_adwords_id"]  == "{adgroupid}"
        assert result["google_creative_id"] is None
        assert result["google_form_id"]     == "12345678"
        assert result["other_field"]        == "unchanged"

    def test_does_not_modify_original(self):
        record = {"google_ad_group_id": 123.0, "google_form_id": 456.0}
        original_val = record["google_ad_group_id"]
        convert_google_ids(record, mode="scalar")
        # Original dict should be unchanged (we work on a copy)
        assert record["google_ad_group_id"] == original_val


class TestConvertGoogleIdsVectorized:

    def test_float_columns_converted(self, sample_df):
        df = sample_df.copy()
        result = convert_google_ids(df, mode="vectorized")
        # Row 0: google_ad_group_id was 98765432.0 → "98765432"
        assert result.iloc[0]["google_ad_group_id"] == "98765432"
        # Row 0: google_form_id was 12345678.0 → "12345678"
        assert result.iloc[0]["google_form_id"]     == "12345678"

    def test_template_string_preserved(self, sample_df):
        df = sample_df.copy()
        result = convert_google_ids(df, mode="vectorized")
        # Row 0: google_adwords_id was "{adgroupid}"
        assert result.iloc[0]["google_adwords_id"] == "{adgroupid}"

    def test_already_string_unchanged(self, sample_df):
        df = sample_df.copy()
        result = convert_google_ids(df, mode="vectorized")
        # Row 1: google_ad_group_id was "55544433" (clean string)
        assert result.iloc[1]["google_ad_group_id"] == "55544433"

    def test_null_becomes_none(self, sample_df):
        df = sample_df.copy()
        result = convert_google_ids(df, mode="vectorized")
        assert result.iloc[3]["google_ad_group_id"] is None

    def test_non_google_columns_untouched(self, sample_df):
        df = sample_df.copy()
        df["other_col"] = "keep_me"
        result = convert_google_ids(df, mode="vectorized")
        assert (result["other_col"] == "keep_me").all()

    def test_missing_column_skipped_gracefully(self):
        """DataFrame without a Google ID column should not raise."""
        df = pd.DataFrame({"google_ad_group_id": [123.0, None], "state": ["TX", "CA"]})
        result = convert_google_ids(df, mode="vectorized")
        assert result.iloc[0]["google_ad_group_id"] == "123"
        assert "google_form_id" not in result.columns  # was never there
