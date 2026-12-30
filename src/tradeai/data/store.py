"""Read and write bar data as Parquet: one file per symbol per month for minute bars."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BAR_COLS = ["open", "high", "low", "close", "volume", "vwap"]


def minute_path(root: Path, symbol: str, month: str) -> Path:
    return Path(root) / "raw" / "alpaca" / symbol / f"{month}.parquet"


def write_minutes(root: Path, symbol: str, bars: pd.DataFrame) -> list[Path]:
    """bars: DatetimeIndex in UTC, columns BAR_COLS. Splits by month and writes."""
    out = []
    bars = bars.sort_index()
    for month, chunk in bars.groupby(bars.index.strftime("%Y-%m")):
        p = minute_path(root, symbol, month)
        p.parent.mkdir(parents=True, exist_ok=True)
        chunk.to_parquet(p)
        out.append(p)
    return out


def read_minutes(root: Path, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    folder = Path(root) / "raw" / "alpaca" / symbol
    files = sorted(folder.glob("*.parquet"))
    if start:
        files = [f for f in files if f.stem >= start[:7]]
    if end:
        files = [f for f in files if f.stem <= end[:7]]
    if not files:
        return pd.DataFrame(columns=BAR_COLS)
    df = pd.concat(pd.read_parquet(f) for f in files).sort_index()
    if start:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.index < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)]
    return df


def to_market_time(df: pd.DataFrame) -> pd.DataFrame:
    """Convert to New York time and keep regular session bars (9:30 to 16:00)."""
    out = df.tz_convert("America/New_York")
    return out.between_time("09:30", "15:59")


def missing_days(df: pd.DataFrame, expected_days: list) -> list:
    have = set(pd.Index(df.index.date).unique())
    return [d for d in expected_days if d not in have]
