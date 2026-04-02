# renuity_ml_features/transformations/credit.py
"""
Credit score extraction and identity match features.
Pandas-only — called by pipeline/batch.py.
"""

import numpy as np
import pandas as pd

from ..constants import RE_EXP_SCORE, RE_VER_SCORE, RE_DEBUG_ZIP


def extract_credit_scores(debug_series: pd.Series, zip_series: pd.Series) -> pd.DataFrame:
    """
    Extract Experian/Versium scores, ZIP match, and versium_creditrating
    from the azure_credit_filter_v_20_debug column.

    Returns pd.DataFrame with columns:
        experian_creditscore, versium_creditscore, versium_creditrating, zip_match
    """
    res = pd.DataFrame(index=debug_series.index)
    res["experian_creditscore"] = (
        debug_series.fillna("").str.extract(RE_EXP_SCORE, expand=False).astype("Int64")
    )
    res["versium_creditscore"] = (
        debug_series.fillna("").str.extract(RE_VER_SCORE, expand=False).astype("Int64")
    )
    res["versium_creditrating"] = res["versium_creditscore"].copy()

    def _norm_zip(s):
        return (
            s.astype(str).str.strip()
             .str.split("-").str[0]
             .str.zfill(5)
             .str[:5]
             .where(s.notna())
        )

    ext_zip  = _norm_zip(debug_series.fillna("").str.extract(RE_DEBUG_ZIP, expand=False))
    form_zip = _norm_zip(zip_series)

    res["zip_match"] = np.where(
        ext_zip.isna() | form_zip.isna(),
        np.nan,
        (ext_zip == form_zip).astype(int),
    )
    return res


def compute_trestle_matches(
    lp_city: pd.Series,
    email: pd.Series,
    first_name: pd.Series,
    trestle_city: pd.Series,
    trestle_email: pd.Series,
    trestle_first_name: pd.Series,
) -> pd.DataFrame:
    """
    Case-insensitive exact match of lead fields against Trestle identity values.
    Returns 1/0 when both sides present, NaN when either side is missing.

    Returns pd.DataFrame with columns: city_match, email_match, first_name_match
    """
    def _vmatch(form, trestle):
        f = form.fillna("").str.strip().str.lower()
        t = trestle.fillna("").str.strip().str.lower()
        both = form.notna() & (f != "") & trestle.notna() & (t != "")
        return pd.Series(
            np.where(~both, np.nan, (f == t).astype(int)),
            index=form.index,
        )

    res = pd.DataFrame(index=lp_city.index)
    res["city_match"]       = _vmatch(lp_city, trestle_city)
    res["email_match"]      = _vmatch(email, trestle_email)
    res["first_name_match"] = _vmatch(first_name, trestle_first_name)
    return res
