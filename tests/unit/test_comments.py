# tests/unit/test_comments.py
"""Unit tests for transformations/comments.py — compute_comment_features."""

import pandas as pd
import pytest

from renuity_ml_features.constants import NO_COMMENT_TEXT
from renuity_ml_features.transformations.comments import compute_comment_features


class TestComputeCommentFeaturesScalar:

    def test_real_comment(self):
        result = compute_comment_features("Interested in walk-in shower replacement", mode="scalar")
        assert result["commentpresent"] == 1
        assert result["commentlength"]  == len("Interested in walk-in shower replacement")

    def test_default_template_exact(self):
        """Exact default template (with double-space) → commentpresent=0."""
        result = compute_comment_features(NO_COMMENT_TEXT, mode="scalar")
        assert result["commentpresent"] == 0
        assert result["commentlength"]  == len(NO_COMMENT_TEXT)

    def test_default_template_case_insensitive(self):
        """Template comparison is case-insensitive."""
        result = compute_comment_features(NO_COMMENT_TEXT.upper(), mode="scalar")
        assert result["commentpresent"] == 0

    def test_none_comment(self):
        result = compute_comment_features(None, mode="scalar")
        assert result["commentpresent"] == 0
        assert result["commentlength"]  == 0

    def test_empty_string(self):
        result = compute_comment_features("", mode="scalar")
        assert result["commentpresent"] == 0
        assert result["commentlength"]  == 0

    def test_whitespace_only(self):
        """Whitespace-only string is stripped → same as empty."""
        result = compute_comment_features("   ", mode="scalar")
        assert result["commentpresent"] == 0
        assert result["commentlength"]  == 0

    def test_commentpresent_is_int_not_bool(self):
        """Must return 0/1 integer, not True/False boolean."""
        r1 = compute_comment_features("A real comment", mode="scalar")
        r0 = compute_comment_features(None, mode="scalar")
        assert r1["commentpresent"] == 1 and type(r1["commentpresent"]) == int
        assert r0["commentpresent"] == 0 and type(r0["commentpresent"]) == int


class TestComputeCommentFeaturesVectorized:

    def test_returns_dataframe(self, sample_df):
        result = compute_comment_features(sample_df["comments"], mode="vectorized")
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"commentlength", "commentpresent"}

    def test_row0_real_comment(self, sample_df):
        result = compute_comment_features(sample_df["comments"], mode="vectorized")
        assert result.iloc[0]["commentpresent"] == 1
        assert result.iloc[0]["commentlength"]  > 0

    def test_row1_default_template(self, sample_df):
        """Row 1 contains exact default template → commentpresent=0."""
        result = compute_comment_features(sample_df["comments"], mode="vectorized")
        assert result.iloc[1]["commentpresent"] == 0
        assert result.iloc[1]["commentlength"]  > 0  # length is still the template length

    def test_row2_empty_string(self, sample_df):
        result = compute_comment_features(sample_df["comments"], mode="vectorized")
        assert result.iloc[2]["commentpresent"] == 0
        assert result.iloc[2]["commentlength"]  == 0

    def test_row3_null(self, sample_df):
        result = compute_comment_features(sample_df["comments"], mode="vectorized")
        assert result.iloc[3]["commentpresent"] == 0
        assert result.iloc[3]["commentlength"]  == 0

    def test_scalar_vectorized_parity(self, sample_df):
        vec = compute_comment_features(sample_df["comments"], mode="vectorized")
        for i, comment in enumerate(sample_df["comments"]):
            scalar = compute_comment_features(comment, mode="scalar")
            assert scalar["commentpresent"] == vec.iloc[i]["commentpresent"], f"Row {i} commentpresent mismatch"
            assert scalar["commentlength"]  == vec.iloc[i]["commentlength"],  f"Row {i} commentlength mismatch"
