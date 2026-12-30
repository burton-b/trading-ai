"""After-close job: top up data, train a challenger, score it on held-out days, swap or keep."""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import load_features  # noqa: E402

from tradeai.agent1.promote import decide, log_decision
from tradeai.agent1.retrain import train_challenger
from tradeai.eval.lockbox import lock_date
from tradeai.replay.calendar import trading_days


def main(skip_pull: bool = False):
    if not skip_pull and os.environ.get("ALPACA_API_KEY"):
        from tradeai.data.alpaca_pull import pull
        import pandas as pd
        pull("SPY", (pd.Timestamp.now() - pd.Timedelta(days=5)).strftime("%Y-%m-%d"))
    s, feats = load_features()
    days = [d for d in trading_days(feats) if d < lock_date(s.raw)]
    as_of = days[-1]
    challenger, holdout = train_challenger(feats, s.raw, as_of)
    s.path("models", "challengers", "x")
    challenger.save(s.data_root / "models" / "challengers" / f"{as_of}.pkl")
    result = decide(challenger, s.data_root / "models" / "champion" / "model.pkl", feats, holdout, s.raw)
    log_decision(s.path("logs", "runs.jsonl"), as_of, result)
    print(f"as of {as_of}: {result}")


if __name__ == "__main__":
    main(skip_pull="--skip-pull" in sys.argv)
