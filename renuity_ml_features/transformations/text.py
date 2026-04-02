# renuity_ml_features/transformations/text.py
"""
Text/URL features — root domain extraction.
Pandas-only — called by pipeline/batch.py.
"""

import pandas as pd
import tldextract


def extract_root_domain(page_url: pd.Series) -> pd.Series:
    """
    Extract registered domain from a URL using tldextract.
    e.g. "https://www.kohlersafeshowers.com/lp-general" → "kohlersafeshowers.com"

    Returns pd.Series[object]
    """
    def _extract(url):
        if pd.isnull(url) or not str(url).strip():
            return None
        try:
            ext    = tldextract.extract(str(url).strip())
            domain = getattr(ext, "top_domain_under_public_suffix", None) or ext.registered_domain
            return domain if domain else None
        except Exception:
            return None

    values = [_extract(v) for v in page_url]
    return pd.Series(values, index=page_url.index, dtype=object)
