# renuity_ml_features/pipeline/__init__.py
from .batch import transform_batch


def record_to_dict(row) -> dict:
    """
    Convert a single-row DataFrame result to a JSON-safe dict.

    Replaces float nan and pd.NA with None so the output can be passed
    directly to json.dumps() without NaN serialization errors.

    API team usage:
        df = pd.DataFrame([snake_record])
        out = transform_batch(df)
        result = record_to_dict(out.iloc[0])
    """
    import math
    result = row.to_dict()
    clean = {}
    for k, v in result.items():
        if v is None:
            clean[k] = None
        else:
            try:
                import pandas as pd
                if pd.isna(v):
                    clean[k] = None
                    continue
            except (TypeError, ValueError):
                pass
            clean[k] = v
    return clean


__all__ = ["transform_batch", "record_to_dict"]