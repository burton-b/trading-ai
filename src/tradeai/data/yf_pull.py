"""Download daily S&P 500 history (1950 onward) from yfinance for Agent 2."""
from __future__ import annotations

import pandas as pd

from tradeai.config import load_settings


def pull_daily(symbol: str | None = None, start: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    s = load_settings()
    symbol = symbol or s["data"]["daily_index"]
    start = start or s["data"]["daily_start"]
    df = yf.download(symbol, start=start, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    out = s.path("raw", "yfinance", f"{symbol.strip('^')}_daily.parquet")
    df.to_parquet(out)
    print(f"{symbol}: {len(df)} days -> {out}")
    return df


def read_daily(symbol: str = "GSPC") -> pd.DataFrame:
    s = load_settings()
    return pd.read_parquet(s.path("raw", "yfinance", f"{symbol}_daily.parquet"))


if __name__ == "__main__":
    pull_daily()
