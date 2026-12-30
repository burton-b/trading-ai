"""Run one replayed day with the current champion model and log every trade."""
from __future__ import annotations

import json

import pandas as pd

from tradeai.agent1.model import SignalModel
from tradeai.agent1.policy import to_position
from tradeai.replay.broker_sim import BrokerSim
from tradeai.replay.engine import replay_day


def model_strategy(model: SignalModel, cfg: dict):
    a1 = cfg["agent1"]

    def strat(visible: pd.DataFrame) -> float:
        p = model.predict_proba(visible.iloc[[-1]])[0]
        return to_position(p, a1["long_threshold"], a1["short_threshold"], a1["allow_short"], a1["max_position"])

    return strat


def run_day(day_feats: pd.DataFrame, model: SignalModel, cfg: dict, log_dir=None) -> dict:
    c = cfg["costs"]
    broker = BrokerSim(spread_bps=c["spread_bps"], slippage_bps=c["slippage_bps"])
    result = replay_day(day_feats, model_strategy(model, cfg), broker)
    if log_dir is not None:
        trades = pd.DataFrame([f.__dict__ for f in broker.fills])
        trades.to_parquet(log_dir / f"{result['day']}.parquet")
        with open(log_dir.parent / "runs.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": "day", **{k: str(v) for k, v in result.items()}}) + "\n")
    return result
