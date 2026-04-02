# tests/unit/test_user_agent.py
"""
Unit tests for transformations/user_agent.py — parse_user_agent (scalar + vectorized).

Validated against 4 UA strings:
  - Facebook in-app iPhone
  - Desktop Chrome / Windows
  - Instagram in-app Samsung Android
  - null UA (all fields → None)
"""

import pandas as pd
import pytest

from renuity_ml_features.transformations.user_agent import parse_user_agent
from tests.conftest import UA_CHROME_WINDOWS, UA_FACEBOOK_IPHONE, UA_INSTAGRAM_SAMSUNG

EXPECTED_COLUMNS = {
    "device_type", "os_name", "os_version", "device_model",
    "app_source", "is_in_app_browser", "is_facebook", "is_instagram",
    "is_webview", "browser_name", "browser_version", "browser_language",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _scalar(ua):
    return parse_user_agent(ua, mode="scalar")

def _vec_first(ua_str):
    """Run vectorized on a single-element Series and return the first row as a dict."""
    s = pd.Series([ua_str])
    df = parse_user_agent(s, mode="vectorized")
    return df.iloc[0].to_dict()


# ============================================================
# Output shape
# ============================================================

class TestParseUserAgentShape:

    def test_scalar_returns_dict_with_all_keys(self):
        result = _scalar(UA_FACEBOOK_IPHONE)
        assert set(result.keys()) == EXPECTED_COLUMNS

    def test_vectorized_returns_dataframe_with_all_columns(self, sample_df):
        result = parse_user_agent(sample_df["trustedform_user_agent"], mode="vectorized")
        assert isinstance(result, pd.DataFrame)
        assert EXPECTED_COLUMNS.issubset(set(result.columns))
        assert len(result) == 4


# ============================================================
# Facebook iPhone UA
# ============================================================

class TestFacebookIphone:

    @pytest.fixture(autouse=True)
    def results(self):
        self.s = _scalar(UA_FACEBOOK_IPHONE)
        self.v = _vec_first(UA_FACEBOOK_IPHONE)

    def test_device_type(self):
        assert self.s["device_type"] == "phone"
        assert self.v["device_type"] == "phone"

    def test_os_name(self):
        assert self.s["os_name"] == "iOS"
        assert self.v["os_name"] == "iOS"

    def test_os_version(self):
        assert self.s["os_version"] == "17.4"
        assert self.v["os_version"] == "17.4"

    def test_device_model(self):
        # FBDV/iPhone15,2 takes priority
        assert self.s["device_model"] == "iPhone15,2"
        assert self.v["device_model"] == "iPhone15,2"

    def test_app_source(self):
        assert self.s["app_source"] == "Facebook"
        assert self.v["app_source"] == "Facebook"

    def test_is_facebook(self):
        assert self.s["is_facebook"] == 1
        assert self.v["is_facebook"] == 1

    def test_is_instagram(self):
        assert self.s["is_instagram"] == 0
        assert self.v["is_instagram"] == 0

    def test_is_in_app_browser(self):
        assert self.s["is_in_app_browser"] == 1
        assert self.v["is_in_app_browser"] == 1

    def test_is_webview(self):
        # Facebook in-app counts as webview
        assert self.s["is_webview"] == 1
        assert self.v["is_webview"] == 1

    def test_browser_name(self):
        assert self.s["browser_name"] == "Facebook"
        assert self.v["browser_name"] == "Facebook"

    def test_browser_language(self):
        assert self.s["browser_language"] == "en_US"
        assert self.v["browser_language"] == "en_US"


# ============================================================
# Desktop Chrome / Windows
# ============================================================

class TestChromeWindows:

    @pytest.fixture(autouse=True)
    def results(self):
        self.s = _scalar(UA_CHROME_WINDOWS)
        self.v = _vec_first(UA_CHROME_WINDOWS)

    def test_device_type(self):
        assert self.s["device_type"] == "desktop"
        assert self.v["device_type"] == "desktop"

    def test_os_name(self):
        assert self.s["os_name"] == "Windows"
        assert self.v["os_name"] == "Windows"

    def test_os_version(self):
        assert self.s["os_version"] == "10.0"
        assert self.v["os_version"] == "10.0"

    def test_device_model_none(self):
        assert self.s["device_model"] is None
        assert self.v["device_model"] is None or pd.isna(self.v["device_model"])

    def test_app_source_none(self):
        # No in-app browser → string "None"
        assert self.s["app_source"] == "None"
        assert self.v["app_source"] == "None"

    def test_is_facebook_zero(self):
        assert self.s["is_facebook"]       == 0
        assert self.s["is_instagram"]      == 0
        assert self.s["is_in_app_browser"] == 0
        assert self.s["is_webview"]        == 0

    def test_browser_name(self):
        assert self.s["browser_name"] == "Chrome"
        assert self.v["browser_name"] == "Chrome"

    def test_browser_version(self):
        assert self.s["browser_version"] == "124.0.0.0"
        assert self.v["browser_version"] == "124.0.0.0"


# ============================================================
# Instagram Samsung Android
# ============================================================

class TestInstagramSamsung:

    @pytest.fixture(autouse=True)
    def results(self):
        self.s = _scalar(UA_INSTAGRAM_SAMSUNG)
        self.v = _vec_first(UA_INSTAGRAM_SAMSUNG)

    def test_device_type(self):
        assert self.s["device_type"] == "phone"

    def test_os_name(self):
        assert self.s["os_name"] == "Android"

    def test_os_version(self):
        assert self.s["os_version"] == "13"

    def test_device_model(self):
        # Samsung SM-XXXX extraction
        assert self.s["device_model"] == "SM-S918B"
        assert self.v["device_model"] == "SM-S918B"

    def test_app_source(self):
        assert self.s["app_source"] == "Instagram"
        assert self.v["app_source"] == "Instagram"

    def test_is_instagram(self):
        assert self.s["is_instagram"] == 1

    def test_is_facebook_zero(self):
        # Instagram should NOT set is_facebook=1
        assert self.s["is_facebook"] == 0

    def test_browser_name(self):
        assert self.s["browser_name"] == "Instagram"

    def test_browser_version(self):
        assert self.s["browser_version"] == "310.0.0.41.109"


# ============================================================
# Null UA — all fields must be None (not "Unknown" or 0)
# ============================================================

class TestNullUA:

    @pytest.fixture(autouse=True)
    def results(self):
        self.s = _scalar(None)
        # Vectorized: single-element Series with None
        s_series = pd.Series([None])
        self.v = parse_user_agent(s_series, mode="vectorized").iloc[0].to_dict()

    def test_scalar_all_none(self):
        for key in EXPECTED_COLUMNS:
            assert self.s[key] is None, f"Expected None for '{key}', got {self.s[key]!r}"

    def test_vectorized_all_none_or_na(self):
        for key in EXPECTED_COLUMNS:
            val = self.v[key]
            assert val is None or pd.isna(val), (
                f"Expected None/NA for '{key}' on null UA, got {val!r}"
            )


# ============================================================
# Edge cases
# ============================================================

class TestEdgeCases:

    def test_android_tablet_no_mobile_keyword(self):
        """Android UA without 'Mobile' keyword → tablet."""
        ua = "Mozilla/5.0 (Linux; Android 13; SM-T870) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
        result = _scalar(ua)
        assert result["device_type"] == "tablet"
        assert result["os_name"]     == "Android"

    def test_crios_maps_to_chrome(self):
        """CriOS token (Chrome on iOS) → browser_name='Chrome'."""
        ua = (
            "Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/116.0.5845.103 "
            "Mobile/15E148 Safari/604.1"
        )
        result = _scalar(ua)
        assert result["browser_name"] == "Chrome"
        assert result["os_name"]      == "iOS"

    def test_tiktok_ua(self):
        """musical_ly token → TikTok app source."""
        ua = (
            "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
            "AppleWebKit/605.1.15 musical_ly_24.5.0 like CriOS/120.0"
        )
        result = _scalar(ua)
        assert result["app_source"]        == "TikTok"
        assert result["is_in_app_browser"] == 1

    def test_scalar_vectorized_parity_all_rows(self, sample_df):
        """Scalar and vectorized must agree on every output column for all 4 rows."""
        vec_df = parse_user_agent(sample_df["trustedform_user_agent"], mode="vectorized")
        for i, ua in enumerate(sample_df["trustedform_user_agent"]):
            scalar = _scalar(ua)
            for col in EXPECTED_COLUMNS:
                v_val = vec_df.iloc[i][col]
                s_val = scalar[col]
                v_null = v_val is None or (isinstance(v_val, float) and pd.isna(v_val))
                s_null = s_val is None
                if v_null and s_null:
                    continue
                assert str(v_val) == str(s_val), (
                    f"Row {i}, col '{col}': scalar={s_val!r}  vec={v_val!r}"
                )
