import numpy as np

from tradeai.auto.fast_backtest import simulate_day
from tradeai.data.synthetic import random_walk_minutes
from tradeai.replay.broker_sim import BrokerSim
from tradeai.replay.engine import replay_day


def test_fast_matches_engine():
    day = random_walk_minutes(days=1, seed=5)
    rng = np.random.default_rng(1)
    tgt = rng.choice([-1.0, 0.0, 1.0], size=len(day))
    i = {"n": 0}

    def strat(visible):
        return tgt[len(visible) - 1]

    b = BrokerSim(spread_bps=1.0, slippage_bps=0.5)
    slow = replay_day(day, strat, b)["return"]
    fast = simulate_day(day["open"].values, day["close"].values, tgt, 1.5, 1)["net"]
    assert abs(slow - fast) < 1e-12


def test_min_hold_cuts_trades():
    day = random_walk_minutes(days=1, seed=5)
    tgt = np.tile([1.0, -1.0], len(day) // 2)
    a = simulate_day(day["open"].values, day["close"].values, tgt, 1.5, 1)
    b = simulate_day(day["open"].values, day["close"].values, tgt, 1.5, 30)
    assert b["fills"] < a["fills"] / 10
