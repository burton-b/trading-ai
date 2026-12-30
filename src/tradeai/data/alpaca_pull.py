"""Download 1-minute bars from Alpaca's free market data plan and save monthly Parquet files."""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd

from tradeai.config import load_settings
from tradeai.data.store import BAR_COLS, write_minutes


def fetch(symbol: str, start: str, end: str) -> pd.DataFrame:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed

    key, secret = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (see config/.env.example)")
    client = StockHistoricalDataClient(key, secret)
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=datetime.fromisoformat(start).replace(tzinfo=timezone.utc),
        end=datetime.fromisoformat(end).replace(tzinfo=timezone.utc),
        feed=DataFeed.IEX,  # free plan feed; SIP history needs the paid plan for the latest 15 min only
        adjustment="all",
    )
    df = client.get_stock_bars(req).df
    if df.empty:
        return pd.DataFrame(columns=BAR_COLS)
    df = df.xs(symbol, level="symbol")
    df.index = pd.to_datetime(df.index, utc=True)
    return df[BAR_COLS]


def pull(symbol: str, start: str, end: str | None = None) -> int:
    s = load_settings()
    end = end or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    total = 0
    # one month at a time keeps requests small and lets a crash resume
    for month_start in pd.date_range(start, end, freq="MS"):
        month_end = min(month_start + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1), pd.Timestamp(end))
        bars = fetch(symbol, month_start.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d"))
        if not bars.empty:
            write_minutes(s.data_root, symbol, bars)
            total += len(bars)
            print(f"{symbol} {month_start:%Y-%m}: {len(bars)} bars")
    return total


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    st = load_settings()
    pull(a.symbol, a.start or st["data"]["minute_start"], a.end)
