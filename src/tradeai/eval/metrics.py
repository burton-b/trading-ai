"""Performance metrics, including the deflated Sharpe ratio (Bailey and Lopez de Prado)."""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, norm, skew


def sharpe(daily_returns, periods: int = 252) -> float:
    r = np.asarray(daily_returns, dtype=float)
    if r.std() == 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(periods))


def max_drawdown(daily_returns) -> float:
    eq = np.cumprod(1 + np.asarray(daily_returns, dtype=float))
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1).min())


def deflated_sharpe(daily_returns, n_trials: int, trial_sharpe_var: float | None = None) -> float:
    """Probability the true Sharpe is above zero after accounting for how many versions you tried.
    Uses per-period (not annualized) Sharpe internally."""
    r = np.asarray(daily_returns, dtype=float)
    T = len(r)
    sr = r.mean() / (r.std() + 1e-12)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    var = trial_sharpe_var if trial_sharpe_var is not None else 1.0 / T
    emc = 0.5772156649
    if n_trials > 1:
        sr0 = np.sqrt(var) * ((1 - emc) * norm.ppf(1 - 1 / n_trials) + emc * norm.ppf(1 - 1 / (n_trials * np.e)))
    else:
        sr0 = 0.0
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(norm.cdf(z))


def summary(daily_returns, benchmark_returns=None) -> dict:
    out = {"total_return": float(np.prod(1 + np.asarray(daily_returns)) - 1),
           "sharpe": sharpe(daily_returns), "max_drawdown": max_drawdown(daily_returns)}
    if benchmark_returns is not None:
        out["benchmark_return"] = float(np.prod(1 + np.asarray(benchmark_returns)) - 1)
        out["beats_benchmark"] = out["total_return"] > out["benchmark_return"]
    return out
