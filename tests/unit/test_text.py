# tests/unit/test_text.py
"""Unit tests for transformations/text.py — extract_root_domain."""

import pandas as pd
import pytest

from renuity_ml_features.transformations.text import extract_root_domain


class TestExtractRootDomainScalar:

    def test_full_url_with_path(self):
        assert extract_root_domain("https://www.kohlersafeshowers.com/lp-general", mode="scalar") == "kohlersafeshowers.com"

    def test_url_without_www(self):
        assert extract_root_domain("https://bath-fitter.com/en-us/locations", mode="scalar") == "bath-fitter.com"

    def test_url_with_query_string(self):
        assert extract_root_domain("https://www.rebaath.com/get-started?utm_source=google", mode="scalar") == "rebaath.com"

    def test_none_returns_none(self):
        assert extract_root_domain(None, mode="scalar") is None

    def test_empty_string_returns_none(self):
        assert extract_root_domain("", mode="scalar") is None

    def test_co_uk_tld(self):
        """Multi-part TLD like .co.uk must return just 'example.co.uk'."""
        result = extract_root_domain("https://www.example.co.uk/path", mode="scalar")
        assert result == "example.co.uk"

    def test_subdomain_stripped(self):
        """Subdomains should be stripped — only registered domain returned."""
        result = extract_root_domain("https://landing.offers.kohlersafeshowers.com/page", mode="scalar")
        assert result == "kohlersafeshowers.com"

    def test_result_has_no_trailing_slash(self):
        result = extract_root_domain("https://example.com/", mode="scalar")
        assert result is not None
        assert not result.endswith("/")


class TestExtractRootDomainVectorized:

    def test_returns_series(self, sample_df):
        result = extract_root_domain(sample_df["trustedform_page_url"], mode="vectorized")
        assert isinstance(result, pd.Series)
        assert len(result) == 4

    def test_row0_domain(self, sample_df):
        result = extract_root_domain(sample_df["trustedform_page_url"], mode="vectorized")
        assert result.iloc[0] == "kohlersafeshowers.com"

    def test_row1_domain(self, sample_df):
        result = extract_root_domain(sample_df["trustedform_page_url"], mode="vectorized")
        assert result.iloc[1] == "bath-fitter.com"

    def test_row3_null_is_none(self, sample_df):
        result = extract_root_domain(sample_df["trustedform_page_url"], mode="vectorized")
        assert result.iloc[3] is None

    def test_scalar_vectorized_parity(self, sample_df):
        vec = extract_root_domain(sample_df["trustedform_page_url"], mode="vectorized")
        for i, url in enumerate(sample_df["trustedform_page_url"]):
            scalar = extract_root_domain(url, mode="scalar")
            v = vec.iloc[i]
            assert (scalar is None and v is None) or (scalar == v), (
                f"Row {i}: scalar={scalar!r}  vec={v!r}"
            )
