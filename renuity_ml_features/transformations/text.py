# renuity_ml_features/transformations/text.py
"""
Text/URL features — root domain extraction.
Handles BOTH scalar (API) and vectorized (ML pandas) inputs.
"""

import logging
import tldextract
from typing import Union, Optional, Literal

from ._utils import _check_mode, _is_missing

logger = logging.getLogger(__name__)


# ============================================================
# PUBLIC API
# ============================================================

def extract_root_domain(
    page_url: Union[str, None, 'pandas.Series'],
    mode: Literal["auto", "scalar", "vectorized"] = "auto",
) -> Union[Optional[str], 'pandas.Series']:
    """
    Extract registered domain from a URL using tldextract.
    e.g. "https://www.kohlersafeshowers.com/lp-general" → "kohlersafeshowers.com"

    Args:
        page_url: str | None (scalar) or pd.Series (vectorized)
        mode:     "auto", "scalar", or "vectorized"

    Returns:
        str | None (scalar) or pd.Series (vectorized)
    """
    is_series = _check_mode(page_url, mode)

    # 1. VECTORIZED (ML BATCH) — list comprehension preserves Python None
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        values = [extract_root_domain(x, mode="scalar") for x in page_url]
        return pd.Series(values, index=page_url.index, dtype=object)

    # 2. SCALAR (API SINGLE RECORD)
    if _is_missing(page_url) or not str(page_url).strip():
        return None
    try:
        ext = tldextract.extract(str(page_url).strip())
        # top_domain_under_public_suffix is the preferred accessor in tldextract >= 3.6
        domain = getattr(ext, "top_domain_under_public_suffix", None) or ext.registered_domain
        return domain if domain else None
    except Exception as e:
        logger.warning("extract_root_domain failed: %s", e)
        return None
