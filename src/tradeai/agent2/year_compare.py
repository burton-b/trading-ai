"""Stage A: compare every day (and the minute-level shape of each day) in the best year vs the worst year.

Output is a per-day table for both years plus a summary of which features differ most.
These are candidate patterns only: they get checked on other years in Stage B before Agent 1 uses them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_profile(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: regular-session minute bars in NY time. One row per day."""
    g = bars.groupby(bars.index.date)
    r = np.log(bars["close"]).groupby(bars.index.date).diff()
    first30 = bars.between_time("09:30", "09:59").groupby(lambda t: t.date())
    last30 = bars.between_time("15:30", "15:59").groupby(lambda t: t.date())
    prof = pd.DataFrame({
        "open": g["open"].first(),
        "close": g["close"].last(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "volume": g["volume"].sum(),
        "intraday_vol": r.groupby(bars.index.date).std() * np.sqrt(390),
        "first30_ret": first30["close"].last() / first30["open"].first() - 1,
        "last30_ret": last30["close"].last() / last30["open"].first() - 1,
    })
    prof["day_ret"] = prof["close"] / prof["open"] - 1
    prof["gap"] = prof["open"] / prof["close"].shift(1) - 1
    prof["range"] = prof["high"] / prof["low"] - 1
    # does the first half hour predict the rest of the day?
    prof["first30_sign_holds"] = np.sign(prof["first30_ret"]) == np.sign(prof["day_ret"])
    return prof


def compare(bars: pd.DataFrame, best_year: int, worst_year: int) -> dict:
    prof = daily_profile(bars)
    yrs = pd.Index(pd.to_datetime(prof.index).year)
    best, worst = prof[yrs == best_year], prof[yrs == worst_year]
    cols = ["day_ret", "gap", "range", "intraday_vol", "first30_ret", "last30_ret"]
    rows = []
    for c in cols:
        a, b = best[c].dropna(), worst[c].dropna()
        pooled = np.sqrt((a.var() + b.var()) / 2) or np.nan
        rows.append({"feature": c, "best_mean": a.mean(), "worst_mean": b.mean(),
                     "effect_size": (a.mean() - b.mean()) / pooled})
    summary = pd.DataFrame(rows).sort_values("effect_size", key=abs, ascending=False)
    hold = {best_year: best["first30_sign_holds"].mean(), worst_year: worst["first30_sign_holds"].mean()}
    return {"days": prof[(yrs == best_year) | (yrs == worst_year)], "summary": summary,
            "first30_sign_holds": hold}
