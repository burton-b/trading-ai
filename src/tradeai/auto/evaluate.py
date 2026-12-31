"""Walk-forward evaluation of one set of settings on a date window. Training only ever uses
days before the block being tested (minus an embargo), and nothing on or after the lockbox."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradeai.auto.fast_backtest import simulate_day, targets_from_probs
from tradeai.eval.lockbox import lock_date
from tradeai.eval.metrics import max_drawdown, sharpe
from tradeai.features.build import FEATURES


def add_labels(feats: pd.DataFrame, horizon: int, margin_bps: float) -> pd.DataFrame:
    df = feats.copy()
    fwd = df["close"].groupby(df.index.date).shift(-horizon) / df["close"] - 1
    m = margin_bps / 1e4
    df["y_up"] = (fwd > m).astype(float).where(fwd.notna())
    df["y_dn"] = (fwd < -m).astype(float).where(fwd.notna())
    return df


def _fit(X, y, prm):
    import lightgbm as lgb

    mdl = lgb.LGBMClassifier(n_estimators=prm["n_estimators"], learning_rate=0.05, num_leaves=prm["num_leaves"],
                             min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             verbose=-1)
    mdl.fit(X, y.astype(int))
    return mdl


def walk_forward(feats: pd.DataFrame, prm: dict, start: str, end: str, cfg: dict) -> pd.DataFrame:
    lock = lock_date(cfg)
    df = add_labels(feats, prm["horizon_bars"], prm["label_margin_bps"])
    day_index = pd.Index(df.index.date)
    days = sorted(day_index.unique())
    test_days = [d for d in days if pd.Timestamp(start).date() <= d <= pd.Timestamp(end).date() and d < lock]
    rows = []
    step = prm["retrain_every_days"]
    for b in range(0, len(test_days), step):
        block = test_days[b:b + step]
        first = days.index(block[0])
        tr_end = first - prm["embargo_days"]
        tr_days = days[max(0, tr_end - prm["retrain_window_days"]):tr_end]
        tr = df[day_index.isin(tr_days)].iloc[::prm["train_stride"]]
        tr = tr.dropna(subset=["y_up"])
        if len(tr) < 1000:
            continue
        m_up = _fit(tr[FEATURES], tr["y_up"], prm)
        m_dn = _fit(tr[FEATURES], tr["y_dn"], prm)
        te = df[day_index.isin(block)]
        p_up, p_dn = m_up.predict_proba(te[FEATURES])[:, 1], m_dn.predict_proba(te[FEATURES])[:, 1]
        te_days = pd.Index(te.index.date)
        for d in block:
            mask = np.asarray(te_days == d)
            if mask.sum() < 30:
                continue
            g = te[mask]
            tgt = targets_from_probs(p_up[mask], p_dn[mask], g["minute_of_day"].values, prm)
            r = simulate_day(g["open"].values, g["close"].values, tgt, cfg["costs"]["spread_bps"] + cfg["costs"]["slippage_bps"],
                             prm["min_hold_bars"])
            r["day"] = d
            r["first_open"], r["last_close"] = g["open"].iloc[0], g["close"].iloc[-1]
            rows.append(r)
    return pd.DataFrame(rows)


def score(res: pd.DataFrame) -> dict:
    if res.empty:
        return {"objective": -99.0}
    net, gross, hold = res["net"].values, res["gross"].values, res["hold"].values
    spy_hold = res["last_close"].iloc[-1] / res["first_open"].iloc[0] - 1   # includes overnight moves
    return {
        "days": len(res),
        "net_return": float(np.prod(1 + net) - 1),
        "gross_return": float(np.prod(1 + gross) - 1),
        "trades_per_day": float(res["fills"].mean()),
        "fees_per_day": float(res["fees"].mean()),
        "max_drawdown": max_drawdown(net),
        "sharpe": sharpe(net),
        "spy_market_hours": float(np.prod(1 + hold) - 1),
        "spy_hold": float(spy_hold),
        "objective": sharpe(net) if net.std() > 0 else 0.0,
        "_net": net,
    }
