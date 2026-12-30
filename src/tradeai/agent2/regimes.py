"""Stage B: a Hidden Markov Model groups 70+ years of daily data into regimes (calm, choppy, selloff).

Labels are produced walk-forward: the model for year Y is fit only on data before Y,
so no day's label uses information from after that day's year started.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    r = np.log(daily["close"]).diff()
    f = pd.DataFrame({"ret": r, "vol20": r.rolling(20).std(), "ret20": r.rolling(20).sum()})
    return f.dropna()


def _fit(X: np.ndarray, n: int, seed: int = 7):
    from hmmlearn.hmm import GaussianHMM

    m = GaussianHMM(n_components=n, covariance_type="full", n_iter=200, random_state=seed)
    m.fit(X)
    return m


def _order_states(m) -> dict:
    """Rename states so 0 = calmest (lowest vol), n-1 = most volatile."""
    order = np.argsort(m.means_[:, 1])
    return {int(s): i for i, s in enumerate(order)}


def walk_forward_labels(daily: pd.DataFrame, n: int = 3, min_years: int = 10) -> pd.Series:
    f = daily_features(daily)
    years = sorted(f.index.year.unique())
    out = []
    for y in years[min_years:]:
        train = f[f.index.year < y]
        test = f[f.index.year == y]
        m = _fit(train.values, n)
        mapping = _order_states(m)
        # filter forward through the year, one day at a time (predict on data up to each day)
        hist = pd.concat([train.iloc[-250:], test])
        states = m.predict(hist.values)[-len(test):]
        out.append(pd.Series([mapping[int(s)] for s in states], index=test.index))
    return pd.concat(out).rename("regime")


REGIME_NAMES = {0: "calm", 1: "choppy", 2: "selloff"}
