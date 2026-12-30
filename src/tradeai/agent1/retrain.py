"""Nightly: train a challenger on a rolling window of recent days (all days, not only losses)."""
from __future__ import annotations

import pandas as pd

from tradeai.agent1.model import SignalModel
from tradeai.eval.lockbox import assert_before_lock


def train_challenger(labeled: pd.DataFrame, cfg: dict, as_of) -> tuple[SignalModel, list]:
    """Returns the challenger and the held-out days it must be scored on."""
    a1 = cfg["agent1"]
    days = sorted(d for d in pd.Index(labeled.index.date).unique() if d <= as_of)
    assert_before_lock(days[-1], cfg)
    holdout = days[-a1["holdout_days"]:]
    train_end = len(days) - a1["holdout_days"] - a1["embargo_days"]
    train_days = days[max(0, train_end - a1["retrain_window_days"]):train_end]
    train = labeled[pd.Index(labeled.index.date).isin(train_days)]
    return SignalModel().fit(train), holdout
