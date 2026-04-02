# renuity_ml_features/transformations/comments.py
"""
Comment features — length and presence detection.
Pandas-only — called by pipeline/batch.py.
"""

import numpy as np
import pandas as pd

from ..constants import NO_COMMENT_TEXT


def compute_comment_features(comments: pd.Series) -> pd.DataFrame:
    """
    Compute comment length and whether a real comment is present.

    commentpresent = 1 if a real non-empty comment exists,
                     0 if empty or matches the default template string.

    Returns pd.DataFrame with columns: commentlength, commentpresent
    """
    text = comments.fillna("").astype(str).str.strip()
    result = pd.DataFrame(index=comments.index)
    result["commentlength"] = text.str.len()
    result["commentpresent"] = np.where(
        (text == "") | (text.str.lower() == NO_COMMENT_TEXT.lower()),
        0,
        1,
    )
    return result
