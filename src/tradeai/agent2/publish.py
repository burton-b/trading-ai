"""Writes Agent 2's outputs where Agent 1's feature builder reads them."""
from __future__ import annotations

import pandas as pd

from tradeai.config import Settings


def write_regimes(s: Settings, labels: pd.Series) -> None:
    labels.index = pd.Index(pd.to_datetime(labels.index).date, name="day")
    labels.to_frame().to_parquet(s.path("regimes", "labels.parquet"))


def read_regimes(s: Settings) -> pd.Series | None:
    p = s.data_root / "regimes" / "labels.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)["regime"]
