import pytest

from tradeai.eval.lockbox import LockboxError, assert_before_lock
from tradeai.eval.metrics import deflated_sharpe, max_drawdown
from tradeai.replay.broker_sim import BrokerSim


def test_round_trip_costs_add_up():
    b = BrokerSim(spread_bps=1.0, slippage_bps=0.5)
    b.target(None, 1.0, 100.0)
    b.target(None, 0.0, 100.0)
    assert b.equity == pytest.approx((1 - 1.5e-4) ** 2)


def test_long_position_tracks_price():
    b = BrokerSim(spread_bps=0, slippage_bps=0)
    b.target(None, 1.0, 100.0)
    b.mark(110.0)
    assert b.equity == pytest.approx(1.10)


def test_lockbox_blocks_test_set(cfg):
    assert_before_lock("2025-12-31", cfg)
    with pytest.raises(LockboxError):
        assert_before_lock("2026-03-02", cfg)


def test_metrics():
    assert max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(-0.5)
    good = [0.002] * 200 + [-0.001] * 50
    assert deflated_sharpe(good, n_trials=1) > deflated_sharpe(good, n_trials=500)
