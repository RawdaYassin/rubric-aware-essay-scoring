"""JSON-safe conversion helpers for aggregate tables and reports."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars and containers to JSON types."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if math.isnan(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and math.isnan(value):
        return None
    # pandas.NA / pandas.NaT are singletons; identity checks avoid treating
    # them as a concrete scalar type across pandas versions.
    if value is pd.NA or value is pd.NaT:
        return None
    if pd.isna(value) is True:
        return None
    return value
