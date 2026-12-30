import numpy as np

from tradeai.data.synthetic import random_walk_minutes
from tradeai.eval.baselines import opening_range_breakout
from tradeai.features.build import add_label, assert_point_in_time, build
from tradeai.replay.broker_sim import BrokerSim
from tradeai.replay.engine import replay_day


def test_features_are_point_in_time():
    bars = random_walk_minutes(days=8)
    assert_point_in_time(bars)


def test_strategy_never_sees_future_rows():
    bars = random_walk_minutes(days=2)
    day = bars[bars.index.date == bars.index[0].date()]
    seen = []

    def spy(visible):
        seen.append(visible.index[-1])
        return 0.0

    replay_day(day, spy, BrokerSim())
    assert all(a < b for a, b in zip(seen, seen[1:]))
    assert seen[-1] < day.index[-1]


def test_random_walk_makes_nothing_after_costs():
    bars = random_walk_minutes(days=40, seed=3)
    rets = []
    broker = BrokerSim(spread_bps=1.0, slippage_bps=0.5)
    for d in sorted(set(bars.index.date)):
        rets.append(replay_day(bars[bars.index.date == d], opening_range_breakout(), broker)["return"])
    # no edge on pure noise: average daily return should not be meaningfully positive
    assert np.mean(rets) < 0.0005


def test_label_is_forward_looking_and_kept_out_of_features():
    from tradeai.features.build import FEATURES

    df = add_label(build(random_walk_minutes(days=3)), 15)
    assert "label" not in FEATURES and "fwd_ret" not in FEATURES
    assert df["label"].notna().sum() > 0
