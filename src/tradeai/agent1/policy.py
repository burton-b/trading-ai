"""Turns a probability into a target position: long, flat or short."""
from __future__ import annotations


def to_position(p: float, long_th: float = 0.55, short_th: float = 0.45,
                allow_short: bool = True, max_pos: float = 1.0) -> float:
    if p != p:  # NaN
        return 0.0
    if p >= long_th:
        return max_pos
    if allow_short and p <= short_th:
        return -max_pos
    return 0.0
