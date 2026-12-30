"""Point-in-time features. Every value at bar t uses only bars up to and including t."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_5", "ret_15", "ret_60", "vol_30", "vol_rel", "vwap_gap",
    "gap_open", "minute_of_day", "regime",
]


def build(bars: pd.DataFrame, regimes: pd.Series | None = None) -> pd.DataFrame:
    """bars: regular-session minute bars in New York time (see store.to_market_time)."""
    df = bars.copy()
    day = df.index.date
    logc = np.log(df["close"])
    g = logc.groupby(day)
    for n in (5, 15, 60):
        df[f"ret_{n}"] = g.diff(n)
    df["vol_30"] = g.diff().groupby(day).transform(lambda s: s.rolling(30, min_periods=10).std())
    # volume vs the average for this minute of day over prior days (shift(1) = past days only)
    mod = df.index.hour * 60 + df.index.minute - 570
    df["minute_of_day"] = mod
    typical = df.groupby(mod)["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    df["vol_rel"] = df["volume"] / typical
    cum_pv = (df["close"] * df["volume"]).groupby(day).cumsum()
    cum_v = df["volume"].groupby(day).cumsum().replace(0, np.nan)
    df["vwap_gap"] = df["close"] / (cum_pv / cum_v) - 1
    first_open = df["open"].groupby(day).transform("first")
    prev_close = df["close"].groupby(day).last().shift(1)
    df["gap_open"] = first_open / pd.Series(day, index=df.index).map(prev_close) - 1
    if regimes is not None:
        df["regime"] = pd.Series(day, index=df.index).map(regimes.to_dict()).astype(float)
    else:
        df["regime"] = np.nan
    return df


def add_label(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Training label: did price rise over the next `horizon` bars, same day only.
    This looks forward on purpose and must never be used as a feature."""
    out = df.copy()
    fwd = out["close"].groupby(out.index.date).shift(-horizon)
    out["fwd_ret"] = fwd / out["close"] - 1
    out["label"] = (out["fwd_ret"] > 0).astype(float).where(out["fwd_ret"].notna())
    return out


def assert_point_in_time(bars: pd.DataFrame, regimes: pd.Series | None = None, n_checks: int = 5) -> None:
    """Rebuild features on truncated data and make sure past values don't change."""
    full = build(bars, regimes)
    idx = np.linspace(len(bars) // 4, len(bars) - 1, n_checks).astype(int)
    for i in idx:
        part = build(bars.iloc[: i + 1], regimes)
        a = full[FEATURES].iloc[i].astype(float)
        b = part[FEATURES].iloc[-1].astype(float)
        if not np.allclose(a.fillna(0), b.fillna(0), atol=1e-12):
            bad = a.index[~np.isclose(a.fillna(0), b.fillna(0))].tolist()
            raise AssertionError(f"lookahead in features at {bars.index[i]}: {bad}")
