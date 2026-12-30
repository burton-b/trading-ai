from __future__ import annotations

import pandas as pd

from tradeai.agent2.publish import read_regimes
from tradeai.config import load_settings
from tradeai.data.store import read_minutes, to_market_time
from tradeai.features.build import add_label, build


def load_features(symbol: str = "SPY", start: str | None = None, end: str | None = None):
    s = load_settings()
    bars = to_market_time(read_minutes(s.data_root, symbol, start, end))
    if bars.empty:
        raise SystemExit("No minute data yet. Run: python -m tradeai.data.alpaca_pull")
    feats = add_label(build(bars, read_regimes(s)), s["agent1"]["horizon_bars"])
    return s, feats


def day_rows(feats: pd.DataFrame, day) -> pd.DataFrame:
    return feats[feats.index.date == day]
