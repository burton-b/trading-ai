"""Replay one past day bar by bar. The strategy only ever sees rows up to the current bar."""
from __future__ import annotations

from typing import Callable

import pandas as pd

from tradeai.replay.broker_sim import BrokerSim

# A strategy gets the visible history (features up to now) and returns a target position.
Strategy = Callable[[pd.DataFrame], float]


def replay_day(feats: pd.DataFrame, strategy: Strategy, broker: BrokerSim, flat_at_close: bool = True) -> dict:
    """feats: one day's rows (features + OHLC). Decision at bar t is filled at bar t+1's open."""
    rows = feats.sort_index()
    pending = None
    broker.last_price = None
    start_equity = broker.equity
    for i, (ts, row) in enumerate(rows.iterrows()):
        if pending is not None:
            broker.target(ts, pending, row["open"])
            pending = None
        broker.mark(row["close"])
        if i < len(rows) - 1:
            visible = rows.iloc[: i + 1]          # the only data the strategy may see
            pending = float(strategy(visible))
    if flat_at_close and broker.position:
        broker.target(rows.index[-1], 0.0, rows["close"].iloc[-1])
    day_ret = broker.equity / start_equity - 1
    hold_ret = rows["close"].iloc[-1] / rows["open"].iloc[0] - 1
    return {
        "day": rows.index[0].date(),
        "return": day_ret,
        "hold_return": hold_ret,
        "excess": day_ret - hold_ret,
        "trades": len([f for f in broker.fills if f.time.date() == rows.index[0].date()]),
    }
