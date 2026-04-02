# renuity_ml_features/transformations/comments.py
"""
Comment features — length and presence detection.
Handles BOTH scalar (API) and vectorized (ML pandas) inputs.

commentpresent returns 0/1 integer (not bool) to match model training schema.
"""

import logging
from ..constants import NO_COMMENT_TEXT
from ._utils import _check_mode, _is_missing

logger = logging.getLogger(__name__)


# ============================================================
# PUBLIC API
# ============================================================

def compute_comment_features(comments, mode="auto"):
    """
    Compute comment length and whether a real comment is present.

    commentpresent = 1 if a real non-empty comment exists,
                     0 if empty or matches the default template string.

    Args:
        comments: str | None (scalar) or pd.Series (vectorized)
        mode:     "auto", "scalar", or "vectorized"

    Returns:
        dict with commentlength (int) and commentpresent (0/1)  (scalar)
        pd.DataFrame with those columns                         (vectorized)
    """
    is_series = _check_mode(comments, mode)

    # 1. VECTORIZED (ML BATCH)
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        import numpy as np

        text = comments.fillna("").astype(str).str.strip()
        result = pd.DataFrame(index=comments.index)
        result["commentlength"] = text.str.len()
        result["commentpresent"] = np.where(
            (text == "") | (text.str.lower() == NO_COMMENT_TEXT.lower()),
            0,
            1,
        )
        return result

    # 2. SCALAR (API SINGLE RECORD)
    text = ("" if _is_missing(comments) else str(comments)).strip()
    return {
        "commentlength":  len(text),
        "commentpresent": 0 if (not text or text.lower() == NO_COMMENT_TEXT.lower()) else 1,
    }
