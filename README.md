# trading-ai

A personal research project: two cooperating agents that study the S&P 500 and try to beat simply holding SPY, trained on my own small models (LightGBM first, then a small PyTorch net on an Intel Arc A750) instead of a general-purpose LLM. Runs on a TrueNAS home server.

> Research and paper trading only. No real money is traded by this code.

## How it works

```mermaid
flowchart TD
    A[Alpaca 1-min bars<br/>SPY 2016 to now] --> S[(Parquet store<br/>on the home server)]
    Y[yfinance daily<br/>S&P 500 1950 to now] --> S
    S --> F[Point-in-time feature builder]

    subgraph Agent2[Agent 2: pattern hunter]
        A2a[Stage A: 2021 vs 2022<br/>every day and minute] --> A2b[Pattern report]
        A2b --> A2c[Stage B: 70+ years<br/>HMM regimes]
        A2c --> A2d[Regime label per day]
    end
    S --> A2a
    A2d -->|regime + tested patterns| F

    subgraph Agent1[Agent 1: day-behind trader]
        P[Pick the day to replay] --> R[Replay bar by bar<br/>no peeking ahead]
        R --> M[Model: long / flat / short]
        M --> X[Simulated fills<br/>spread + slippage]
        X --> L[Trade log]
        L --> T[Nightly retrain: challenger]
        T --> H[Score on held-out days<br/>purged + embargoed]
        H --> D{Beats champion?}
        D -->|yes| SW[Swap in challenger]
        D -->|no| K[Keep champion]
        SW --> P
        K --> P
    end
    F --> R
    L --> B[Benchmark vs buy-and-hold SPY]
    B --> LB[Locked 2026 test set<br/>opened once, deflated Sharpe]
    LB --> PT[Paper trade on Alpaca]
```

**Agent 1** replays past market days one bar at a time, so at 10:31 it only knows what happened up to 10:31. It trades its plan during the session, then after the close it trains a challenger model on the last ~18 months and swaps it in only if it beats the current champion on days neither model trained on.

**Agent 2** first compares every trading day of the S&P's best recent year (2021) against its worst (2022), then checks whether those patterns hold across 70+ years of daily data using a Hidden Markov Model that labels each day as calm, choppy or selloff. Its regime label becomes a feature for Agent 1.

## Keeping it honest

- Features are point-in-time; `tests/test_no_lookahead.py` rebuilds them on truncated data and fails if any value changes.
- A strategy on pure random-walk data must make nothing after costs.
- Every trade pays spread + slippage.
- Validation is purged and embargoed (López de Prado).
- All of 2026 is a locked test set (`eval/lockbox.py`), opened once at the end and scored with the deflated Sharpe ratio (Bailey & López de Prado).

## Layout

```
config/          settings.yaml (all knobs), .env.example (API keys go in an untracked .env)
src/tradeai/
  data/          Alpaca + yfinance downloads, Parquet store, synthetic data for tests
  features/      point-in-time features and the forward-looking training label
  replay/        bar-by-bar replay engine, simulated broker, trading calendar
  agent1/        LightGBM signal model, policy, day session, nightly retrain, champion/challenger
  agent2/        Stage A year comparison, Stage B HMM regimes, publishing labels
  eval/          baselines, metrics (incl. deflated Sharpe), purged splits, lockbox
  nn/            phase 6: small temporal CNN on Intel Arc (PyTorch XPU)
jobs/            day_session, nightly, weekly_agent2, backfill
dashboard/       writes reports/dashboard.html
docker/          Ubuntu 24.04 + PyTorch XPU image, cron schedule, compose file for TrueNAS
tests/
```

## Quick start

```bash
pip install -e ".[dev]"
pytest                                   # runs on synthetic data, no keys needed
cp config/.env.example .env              # add free Alpaca keys
python -m tradeai.data.alpaca_pull       # SPY minute bars 2016 to now
python jobs/weekly_agent2.py             # daily S&P history, Stage A report, regimes
python jobs/backfill.py --start 2018-01-01 --end 2018-03-31
python dashboard/app.py
```

## Running it on a TrueNAS server

1. Make a dataset, e.g. `Apps/trading`, with folders `data/` and `secrets/`.
2. Create the key file outside the repo, readable by root only:
   ```bash
   install -d -m 700 /mnt/POOL/Apps/trading/secrets
   install -m 600 config/.env.example /mnt/POOL/Apps/trading/secrets/alpaca.env
   nano /mnt/POOL/Apps/trading/secrets/alpaca.env   # paste your Alpaca keys here
   ```
3. Apps > Custom App > Install via YAML with `docker/compose.yaml` (set `POOL`).

Keys never go in the repo: `.env` and `*.env` are gitignored, and the container reads them from the server file at start.

## Self-improvement loop

`python -m tradeai.auto.improve` tunes Agent 1 on its own. Each round it tries one change at a time (hold time, confidence thresholds, shorting on/off, fee-aware labels, prediction horizon, trading hours, training window, model size), scores it walk-forward on the validation window (Mar 2022 to Dec 2024), and keeps it only if it beats the current version by a clear margin. Knobs that helped before are tried first next round. 2025 is a confirm window that's logged but never used to decide, and 2026 stays locked.

Every trial goes to `reports/fixes.csv` (one row per change: before/after return after and before fees, trades and fees per day, max drawdown, Sharpe, SPY hold on the same days, deflated Sharpe). Kept changes also go to `reports/FIXES.md`. `reports/MILESTONE.txt` appears when a version beats holding SPY after fees on both validation and confirm, with a deflated Sharpe above 0.95.

## Schedule on the server (New York time)

| When | Job |
|---|---|
| Weekdays 16:30 | pull the newest SPY bars |
| Every night 18:00 | `tradeai.auto.improve` (up to 10 hours) |
| Saturday 8:00 | `weekly_agent2.py` |

The day-by-day replay jobs (`day_session.py`, `nightly.py`) are paused while 2026 is the locked test year.

## Build order

1. Container on the server with PyTorch XPU
2. Data pipeline
3. Replay engine + baselines
4. Agent 1 v1 (LightGBM + nightly retrain)
5. Agent 2 (Stage A, then Stage B regimes)
6. Own neural net on the A750
7. Final check on the locked test set
8. Paper trading
