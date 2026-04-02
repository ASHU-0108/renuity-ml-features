# renuity_ml_features/transformations/questions.py
"""
Question field mapping.
Handles BOTH scalar (API) and vectorized (ML pandas) inputs.
"""

import logging
from typing import Union, Dict, List, Any, Literal
from ._utils import _check_mode

logger = logging.getLogger(__name__)

# ============================================================
# PUBLIC API
# ============================================================

def map_questions(
    search_terms: Union[List[Dict[str, Any]], None, 'pandas.Series'],
    question_mapping: Dict[str, str],
    mode: Literal["auto", "scalar", "vectorized"] = "auto"
) -> Union[Dict[str, str], 'pandas.DataFrame']:
    """
    Map {question, answer} pairs to question_N field names.

    Args:
        search_terms:     list[dict] | None (scalar) or pd.Series of lists (vectorized)
        question_mapping: dict — always a plain dict (not Series)
        mode:             "auto", "scalar", or "vectorized"

    Returns:
        dict (scalar) or pd.DataFrame (vectorized)
    """
    # Note: only validate search_terms, not question_mapping (always a dict)
    is_series = _check_mode(search_terms, mode)

    # 1. VECTORIZED (ML BATCH) — .apply() (list-of-dicts input, can't vectorize natively)
    if mode == "vectorized" or (mode == "auto" and is_series):
        import pandas as pd
        
        results = search_terms.apply(
            lambda x: map_questions(x, question_mapping, mode="scalar")
        )
        return pd.DataFrame(results.tolist(), index=search_terms.index)

    # 2. SCALAR (API SINGLE RECORD)
    result = {}
    
    # Protective check: safely catches None, NaN, and invalid types
    if not isinstance(search_terms, list):
        return result
        
    for item in search_terms:
        # Extra protection just in case a list item isn't a dict
        if not isinstance(item, dict):
            continue
            
        question_text = (item.get("question") or "").strip()
        answer = (item.get("answer") or "").strip()
        
        if not question_text:
            continue
            
        field_name = question_mapping.get(question_text)
        
        if not field_name:
            logger.debug("Question not in mapping: '%s'", question_text)
            continue
            
        if field_name not in result:
            result[field_name] = answer
            
    return result