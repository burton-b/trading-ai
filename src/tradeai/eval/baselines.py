"""Baselines every model has to beat."""
from __future__ import annotations

import pandas as pd


def buy_and_hold(visible: pd.DataFrame) -> float:
    return 1.0


def opening_range_breakout(minutes: int = 30):
    """Go long above the first `minutes` high, short below the low, flat inside."""
    def strat(visible: pd.DataFrame) -> float:
        if len(visible) <= minutes:
            return 0.0
        rng = visible.iloc[:minutes]
        px = visible["close"].iloc[-1]
        if px > rng["high"].max():
            return 1.0
        if px < rng["low"].min():
            return -1.0
        return 0.0
    return strat


def always_flat(visible: pd.DataFrame) -> float:
    return 0.0
