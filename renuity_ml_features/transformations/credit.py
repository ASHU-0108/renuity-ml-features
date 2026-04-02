# renuity_ml_features/transformations/credit.py
"""
Credit score extraction and identity match features.
Handles BOTH scalar (API) and vectorized (ML pandas) inputs.
"""

import logging
from ..constants import RE_EXP_SCORE, RE_VER_SCORE, RE_DEBUG_ZIP
from ._utils import _check_mode, _is_missing

logger = logging.getLogger(__name__)


# ============================================================
# PUBLIC API
# ============================================================

def extract_credit_scores(debug_data, addr_zip, mode="auto"):
    """
    Extract Experian/Versium scores, ZIP match, and versium_creditrating
    from the azure_credit_filter_v_20_debug string.

    ZIP match is 1/0/NaN (int) — handles ZIP+4 format and leading-zero loss.

    Args:
        debug_data: str | None (scalar) or pd.Series (vectorized)
        addr_zip:   str | None (scalar) or pd.Series (vectorized)
        mode:       "auto", "scalar", or "vectorized"

    Returns:
        dict with keys experian_creditscore, versium_creditscore,
                       versium_creditrating, zip_match  (scalar)
        pd.DataFrame with those columns                             (vectorized)
    """
    is_series = _check_mode(debug_data, mode, addr_zip)

    # 1. VECTORIZED (ML BATCH)
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        import numpy as np

        res = pd.DataFrame(index=debug_data.index)
        res["experian_creditscore"] = (
            debug_data.fillna("").str.extract(RE_EXP_SCORE, expand=False).astype("Int64")
        )
        res["versium_creditscore"] = (
            debug_data.fillna("").str.extract(RE_VER_SCORE, expand=False).astype("Int64")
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

        ext_zip  = _norm_zip(debug_data.fillna("").str.extract(RE_DEBUG_ZIP, expand=False))
        form_zip = _norm_zip(addr_zip)

        res["zip_match"] = np.where(
            ext_zip.isna() | form_zip.isna(),
            np.nan,
            (ext_zip == form_zip).astype(int),
        )
        return res

    # 2. SCALAR (API SINGLE RECORD)
    res = {
        "experian_creditscore": None,
        "versium_creditscore": None,
        "versium_creditrating": None,
        "zip_match": None,
    }
    if _is_missing(debug_data):
        return res

    d_str = str(debug_data).strip()

    if m := RE_EXP_SCORE.search(d_str):
        res["experian_creditscore"] = int(m.group(1))
    if m := RE_VER_SCORE.search(d_str):
        res["versium_creditscore"] = int(m.group(1))
        res["versium_creditrating"] = res["versium_creditscore"]

    if (m := RE_DEBUG_ZIP.search(d_str)) and not _is_missing(addr_zip):
        debug_zip = m.group(1).split("-")[0].zfill(5)[:5]
        form_zip  = str(addr_zip).strip().split("-")[0].zfill(5)[:5]
        res["zip_match"] = 1 if debug_zip == form_zip else 0

    return res


def compute_trestle_matches(
    lp_city, email, first_name,
    trestle_city, trestle_email, trestle_first_name,
    mode="auto",
):
    """
    Case-insensitive exact match of lead fields against Trestle identity values.
    Returns 1/0 when both sides present, NaN when either side is missing.

    Args:
        lp_city, email, first_name:                  str | None or pd.Series
        trestle_city, trestle_email, trestle_first_name: str | None or pd.Series
        mode: "auto", "scalar", or "vectorized"

    Returns:
        dict with keys city_match, email_match, first_name_match  (scalar)
        pd.DataFrame with those columns                           (vectorized)
    """
    is_series = _check_mode(lp_city, mode, email, first_name,
                            trestle_city, trestle_email, trestle_first_name)

    # 1. VECTORIZED (ML BATCH)
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        import numpy as np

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

    # 2. SCALAR (API SINGLE RECORD)
    def _match(a, b):
        if _is_missing(a) or _is_missing(b):
            return None
        a_s, b_s = str(a).strip().lower(), str(b).strip().lower()
        if not a_s or not b_s:
            return None
        return 1 if a_s == b_s else 0

    return {
        "city_match":       _match(lp_city, trestle_city),
        "email_match":      _match(email, trestle_email),
        "first_name_match": _match(first_name, trestle_first_name),
    }
