# renuity_ml_features/transformations/questions.py
"""
Question field mapping — scalar only, used by pipeline/record.py.
ML team has question fields directly in their DataFrame.
"""

from typing import Any, Dict


def map_questions(
    search_terms: Any,
    question_mapping: Dict[str, str],
) -> Dict[str, str]:
    """
    Map {question, answer} pairs to standardised field names.

    Args:
        search_terms:     list[dict] | None
        question_mapping: dict mapping question text -> field name

    Returns:
        dict with mapped fields
    """
    result = {}
    if not isinstance(search_terms, list):
        return result
    for item in search_terms:
        if not isinstance(item, dict):
            continue
        question_text = (item.get("question") or "").strip()
        answer        = (item.get("answer")   or "").strip()
        if not question_text:
            continue
        field_name = question_mapping.get(question_text)
        if field_name and field_name not in result:
            result[field_name] = answer
    return result
