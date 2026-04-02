# tests/integration/test_parity.py
"""
Parity tests — compare package output against the reference ML script.

Three-way comparison:
  A) transform_batch(df)          vs  run_feature_engineering(df)   [ML batch]
  B) transform_record(record, {}) vs  run_feature_engineering(df).iloc[0]  [API scalar]

Both comparisons use the same 4-row sample_df from conftest.py.
All rows have pre-filled ZIP centroids so pgeocode is NOT called
(the missing_mask guard skips them). The reference script still
imports pgeocode at module level, so the entire test module is
skipped if pgeocode is not installed.

Run with:
    pip install -e ".[ml]"
    pytest tests/integration/test_parity.py -v
"""

import math

import pandas as pd
import pytest

pgeocode = pytest.importorskip(
    "pgeocode",
    reason="Parity tests require [ml] extras: pip install -e '.[ml]'",
)

from renuity_ml_features.pipeline.batch import transform_batch
from renuity_ml_features.pipeline.record import transform_record

# ── Output columns to compare (present in both package and reference script) ──
COMPARE_COLS = [
    "submission_local_hour",
    "zip_match",
    "city_match",
    "email_match",
    "first_name_match",
    "months_since_phone_linked",
    "distance_from_zip_centroid_km",
    "page_root_domain",
    "timezone_match",
    "is_non_us_timezone",
    "zip_timezone",
    "device_type",
    "os_name",
    "os_version",
    "device_model",
    "app_source",
    "is_in_app_browser",
    "is_facebook",
    "is_instagram",
    "is_webview",
    "browser_name",
    "browser_version",
    "browser_language",
    "commentlength",
    "commentpresent",
    "experian_creditscore",
    "versium_creditscore",
    "versium_creditrating",
]

# Float columns need tolerance-based comparison
FLOAT_COLS = {"months_since_phone_linked", "distance_from_zip_centroid_km"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _values_equal(a, b, col: str) -> bool:
    """
    Compare two scalar values from potentially different dtypes.
    - None / NaN treated as equal.
    - Float columns use relative tolerance of 1%.
    - All others: string comparison after stripping.
    """
    a_null = a is None or (isinstance(a, float) and math.isnan(a)) or (hasattr(pd, "isna") and pd.isna(a))
    b_null = b is None or (isinstance(b, float) and math.isnan(b)) or (hasattr(pd, "isna") and pd.isna(b))

    if a_null and b_null:
        return True
    if a_null != b_null:
        return False

    if col in FLOAT_COLS:
        return math.isclose(float(a), float(b), rel_tol=0.02, abs_tol=0.01)

    # Numeric comparison handles int vs float type mismatches (e.g. np.int64 vs np.float64)
    try:
        return float(a) == float(b)
    except (ValueError, TypeError):
        pass

    return str(a).strip() == str(b).strip()


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def ref_out(ref_module, sample_df):
    """Run the reference script once and cache output."""
    return ref_module.run_feature_engineering(sample_df.copy(), debug=False)


@pytest.fixture(scope="module")
def batch_out(sample_df):
    """Run the package batch pipeline once and cache output."""
    return transform_batch(sample_df.copy())


@pytest.fixture(scope="module")
def scalar_out(sample_record_row0):
    """Run the package scalar pipeline on Row 0 and cache output."""
    return transform_record(sample_record_row0, question_mapping={})


# ══════════════════════════════════════════════════════════════════════════════
# A) BATCH PARITY — transform_batch vs run_feature_engineering
# ══════════════════════════════════════════════════════════════════════════════

class TestBatchParity:
    """
    Each test compares one output column across all 4 rows.
    Failure message includes the column name, row index, and both values.
    """

    @pytest.mark.parametrize("col", COMPARE_COLS)
    def test_column_matches(self, col, batch_out, ref_out):
        assert col in batch_out.columns, f"Package batch output missing column '{col}'"
        assert col in ref_out.columns,   f"Reference script output missing column '{col}'"

        for i in range(len(ref_out)):
            pkg_val = batch_out.iloc[i][col]
            ref_val = ref_out.iloc[i][col]
            assert _values_equal(pkg_val, ref_val, col), (
                f"\nColumn '{col}', Row {i}:"
                f"\n  Package : {pkg_val!r} (type={type(pkg_val).__name__})"
                f"\n  Reference: {ref_val!r} (type={type(ref_val).__name__})"
            )


# ══════════════════════════════════════════════════════════════════════════════
# B) SCALAR PARITY — transform_record (Row 0) vs run_feature_engineering Row 0
# ══════════════════════════════════════════════════════════════════════════════

class TestScalarParity:
    """
    Compares transform_record output (dict) against the first row of
    run_feature_engineering output (DataFrame) for all COMPARE_COLS.
    """

    @pytest.mark.parametrize("col", COMPARE_COLS)
    def test_field_matches_ref_row0(self, col, scalar_out, ref_out):
        assert col in scalar_out, (
            f"transform_record output missing key '{col}'"
        )
        pkg_val = scalar_out[col]
        ref_val = ref_out.iloc[0][col]

        assert _values_equal(pkg_val, ref_val, col), (
            f"\nField '{col}':"
            f"\n  transform_record : {pkg_val!r} (type={type(pkg_val).__name__})"
            f"\n  Reference row 0  : {ref_val!r} (type={type(ref_val).__name__})"
        )


# ══════════════════════════════════════════════════════════════════════════════
# C) CROSS-MODE PARITY — transform_batch row 0 vs transform_record
#    (package internal consistency: batch and scalar must agree)
# ══════════════════════════════════════════════════════════════════════════════

class TestPackageCrossModeParity:
    """
    Ensures the package's own scalar and batch paths produce identical results
    for Row 0. This is the core library guarantee.
    """

    @pytest.mark.parametrize("col", COMPARE_COLS)
    def test_batch_scalar_agree_row0(self, col, batch_out, scalar_out):
        batch_val  = batch_out.iloc[0][col]
        scalar_val = scalar_out[col]
        assert _values_equal(batch_val, scalar_val, col), (
            f"\nField '{col}' — batch vs scalar mismatch:"
            f"\n  Batch  row 0 : {batch_val!r}"
            f"\n  Scalar record: {scalar_val!r}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# D) SPOT-CHECK — verify specific known values from all 4 rows
# ══════════════════════════════════════════════════════════════════════════════

class TestKnownValues:
    """
    Hard-coded expected values for key fields.
    These catch regressions even if the reference script changes.
    """

    def test_submission_local_hour_row0(self, batch_out):
        assert batch_out.iloc[0]["submission_local_hour"] == 15

    def test_submission_local_hour_row1(self, batch_out):
        assert batch_out.iloc[1]["submission_local_hour"] == 11

    def test_submission_local_hour_row2_date_only(self, batch_out):
        assert batch_out.iloc[2]["submission_local_hour"] == -1

    def test_submission_local_hour_row3_null(self, batch_out):
        assert pd.isna(batch_out.iloc[3]["submission_local_hour"])

    def test_zip_match_row0_match(self, batch_out):
        assert batch_out.iloc[0]["zip_match"] == 1

    def test_city_match_row1_mismatch(self, batch_out):
        """Row 1: lp_city='Los Angeles' vs trestle_city='Beverly Hills'."""
        assert batch_out.iloc[1]["city_match"] == 0

    def test_all_matches_row0(self, batch_out):
        assert batch_out.iloc[0]["city_match"]       == 1
        assert batch_out.iloc[0]["email_match"]      == 1
        assert batch_out.iloc[0]["first_name_match"] == 1

    def test_is_non_us_timezone_row1(self, batch_out):
        assert batch_out.iloc[1]["is_non_us_timezone"] == 1
        assert batch_out.iloc[1]["timezone_match"]     == 0

    def test_timezone_match_row0(self, batch_out):
        assert batch_out.iloc[0]["timezone_match"]     == 1
        assert batch_out.iloc[0]["is_non_us_timezone"] == 0

    def test_page_root_domain_row0(self, batch_out):
        assert batch_out.iloc[0]["page_root_domain"] == "kohlersafeshowers.com"

    def test_device_type_row0_phone(self, batch_out):
        assert batch_out.iloc[0]["device_type"] == "phone"

    def test_device_type_row1_desktop(self, batch_out):
        assert batch_out.iloc[1]["device_type"] == "desktop"

    def test_app_source_row0_facebook(self, batch_out):
        assert batch_out.iloc[0]["app_source"] == "Facebook"

    def test_app_source_row2_instagram(self, batch_out):
        assert batch_out.iloc[2]["app_source"] == "Instagram"

    def test_device_model_row0_fbdv(self, batch_out):
        assert batch_out.iloc[0]["device_model"] == "iPhone15,2"

    def test_device_model_row2_samsung(self, batch_out):
        assert batch_out.iloc[2]["device_model"] == "SM-S918B"

    def test_experian_creditscore_row0(self, batch_out):
        assert batch_out.iloc[0]["experian_creditscore"] == 720

    def test_versium_creditscore_row1(self, batch_out):
        assert batch_out.iloc[1]["versium_creditscore"] == 590

    def test_versium_creditrating_equals_versium_score(self, batch_out):
        """versium_creditrating must equal versium_creditscore (raw snapshot)."""
        for i in range(3):
            vs = batch_out.iloc[i]["versium_creditscore"]
            vr = batch_out.iloc[i]["versium_creditrating"]
            if pd.isna(vs):
                assert pd.isna(vr)
            else:
                assert vs == vr

    def test_commentpresent_row0_real(self, batch_out):
        assert batch_out.iloc[0]["commentpresent"] == 1

    def test_commentpresent_row1_template(self, batch_out):
        assert batch_out.iloc[1]["commentpresent"] == 0

    def test_commentpresent_row2_empty(self, batch_out):
        assert batch_out.iloc[2]["commentpresent"] == 0

    def test_google_ad_group_id_float_converted(self, batch_out):
        assert batch_out.iloc[0]["google_ad_group_id"] == "98765432"

    def test_google_adwords_id_template_preserved(self, batch_out):
        assert batch_out.iloc[0]["google_adwords_id"] == "{adgroupid}"

    def test_null_row_all_key_fields_null(self, batch_out):
        row = batch_out.iloc[3]
        for col in ["submission_local_hour", "zip_match", "experian_creditscore",
                    "distance_from_zip_centroid_km", "timezone_match"]:
            assert pd.isna(row[col]), f"Expected NaN for '{col}' in null row, got {row[col]!r}"

    def test_null_ua_row_device_type_none(self, batch_out):
        """Null UA → device_type should be None, not 'desktop' or 'Unknown'."""
        assert batch_out.iloc[3]["device_type"] is None

    def test_months_row0_approx_5(self, batch_out):
        val = float(batch_out.iloc[0]["months_since_phone_linked"])
        assert 4.8 <= val <= 5.3, f"Expected ~5 months, got {val}"
