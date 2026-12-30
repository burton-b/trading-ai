"""Fake minute bars (random walk) for tests and for trying the pipeline before you have Alpaca keys.
No strategy should make money on this after costs: that's what the lookahead test checks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def random_walk_minutes(start: str = "2021-01-04", days: int = 60, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bdays = pd.bdate_range(start, periods=days)
    frames, px = [], 400.0
    for d in bdays:
        idx = pd.date_range(f"{d:%Y-%m-%d} 09:30", periods=390, freq="min", tz="America/New_York")
        r = rng.normal(drift, 0.0006, 390)
        close = px * np.exp(np.cumsum(r))
        open_ = np.r_[px * np.exp(rng.normal(0, 0.002)), close[:-1]]
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0002, 390)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0002, 390)))
        vol = rng.integers(20_000, 200_000, 390).astype(float)
        frames.append(pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                                    "volume": vol, "vwap": (high + low + close) / 3}, index=idx))
        px = close[-1]
    return pd.concat(frames)
