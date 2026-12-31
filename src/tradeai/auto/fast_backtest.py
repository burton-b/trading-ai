"""Fast day simulator. Same rules as replay/engine.py (decide on bar t, fill at bar t+1's open,
flat at the close, cost per unit traded) but works on precomputed signals, so a whole
walk-forward test takes minutes instead of hours. tests/test_fast_backtest.py checks it
matches the bar-by-bar engine exactly."""
from __future__ import annotations

import numpy as np


def simulate_day(open_: np.ndarray, close: np.ndarray, target: np.ndarray, cost_bps: float,
                 min_hold: int = 1) -> dict:
    """target[i] = desired position decided at bar i (filled at open[i+1]).
    min_hold: bars a new position must be held before it can change again."""
    n = len(close)
    c = cost_bps / 1e4
    eq, pos, last, held, fills, fees = 1.0, 0.0, None, 10**9, 0, 0.0
    pending = None
    for i in range(n):
        if pending is not None and pending != pos and held >= min_hold:
            if last is not None and pos:
                eq *= 1 + pos * (open_[i] / last - 1)
            last = open_[i]
            fee = abs(pending - pos) * c
            eq *= 1 - fee
            fees += fee
            fills += 1
            pos, held = pending, 0
        if last is not None and pos:
            eq *= 1 + pos * (close[i] / last - 1)
        last = close[i]
        held += 1
        pending = float(target[i]) if i < n - 1 else None
    if pos:
        fee = abs(pos) * c
        eq *= 1 - fee
        fees += fee
        fills += 1
    return {"net": eq - 1, "fees": fees, "fills": fills, "gross": (eq / max(1 - fees, 1e-12)) - 1 if fees < 1 else eq - 1,
            "hold": close[-1] / open_[0] - 1}


def targets_from_probs(p_up: np.ndarray, p_dn: np.ndarray, minute: np.ndarray, prm: dict) -> np.ndarray:
    long_ = (p_up >= prm["long_threshold"]) & (p_up > p_dn)
    short = (p_dn >= prm["short_threshold"]) & (p_dn > p_up) & bool(prm["allow_short"])
    t = np.where(long_, prm["max_position"], np.where(short, -prm["max_position"], 0.0))
    t[minute < prm["start_minute"]] = 0.0
    t[minute >= prm["flat_after_minute"]] = 0.0
    return t
