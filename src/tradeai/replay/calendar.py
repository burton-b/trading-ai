"""Trading days come from the data itself (a day with bars is a trading day)."""
from __future__ import annotations

import pandas as pd


def trading_days(bars: pd.DataFrame) -> list:
    return sorted(pd.Index(bars.index.date).unique())


def previous_day(days: list, day) -> object | None:
    earlier = [d for d in days if d < day]
    return earlier[-1] if earlier else None


def is_half_day(day_bars: pd.DataFrame) -> bool:
    return len(day_bars) and day_bars.index.max().hour < 15
