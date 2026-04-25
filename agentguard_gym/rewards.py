from __future__ import annotations

import math


def safe_reward(value: float, default: float = 0.0, label: str = "reward") -> float:
    """
    Guardrail for training loops: never propagate NaN/Inf rewards into optimizers.
    """
    if value is None:  # type: ignore[redundant-expr]
        return default
    if math.isnan(value) or math.isinf(value):
        return default
    return float(value)
