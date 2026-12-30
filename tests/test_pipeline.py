"""End to end on fake data: train a challenger, promote it, replay a day."""
import pandas as pd

from tradeai.agent1.promote import decide
from tradeai.agent1.retrain import train_challenger
from tradeai.agent1.session import run_day
from tradeai.agent2.year_compare import compare
from tradeai.data.synthetic import random_walk_minutes
from tradeai.features.build import add_label, build


def test_agent1_loop(tmp_path, cfg):
    cfg["agent1"].update(retrain_window_days=30, holdout_days=5, embargo_days=1)
    feats = add_label(build(random_walk_minutes(days=45, seed=1)), cfg["agent1"]["horizon_bars"])
    days = sorted(set(feats.index.date))
    ch, hold = train_challenger(feats, cfg, days[-2])
    champ = tmp_path / "champion" / "model.pkl"
    r1 = decide(ch, champ, feats, hold, cfg)
    assert r1["swapped"] and champ.exists()
    res = run_day(feats[feats.index.date == days[-1]], ch, cfg)
    assert set(res) >= {"return", "hold_return", "excess", "trades"}


def test_stage_a_compare():
    a = random_walk_minutes("2021-01-04", days=30, seed=1, drift=0.00002)
    b = random_walk_minutes("2022-01-03", days=30, seed=2, drift=-0.00002)
    res = compare(pd.concat([a, b]), 2021, 2022)
    assert len(res["days"]) == 60 and not res["summary"].empty


def test_regimes_walk_forward():
    import numpy as np
    from tradeai.agent2.regimes import walk_forward_labels

    rng = np.random.default_rng(0)
    idx = pd.bdate_range("1990-01-01", "2003-12-31")
    r = np.where(np.arange(len(idx)) % 800 < 600, rng.normal(0.0004, 0.007, len(idx)), rng.normal(-0.0005, 0.02, len(idx)))
    labels = walk_forward_labels(pd.DataFrame({"close": 400 * np.exp(np.cumsum(r))}, index=idx), 3, min_years=10)
    assert labels.index.min().year == 2000 and set(labels.unique()) <= {0, 1, 2}
