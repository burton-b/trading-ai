"""Fast mode: walk through history day by day (train, replay, retrain) without waiting for real days.
Example: python jobs/backfill.py --start 2017-01-01 --end 2017-03-31"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import day_rows, load_features  # noqa: E402

from tradeai.agent1.model import SignalModel
from tradeai.agent1.promote import decide, log_decision
from tradeai.agent1.retrain import train_challenger
from tradeai.agent1.session import run_day
from tradeai.replay.calendar import trading_days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--retrain-every", type=int, default=5, help="days between retrains (1 = every night)")
    a = ap.parse_args()
    s, feats = load_features()
    days = trading_days(feats)
    run = [d for d in days if a.start <= str(d) <= a.end]
    champ = s.data_root / "models" / "champion" / "model.pkl"
    log_dir = s.path("logs", "trades", "x").parent
    for i, day in enumerate(run):
        prev = [d for d in days if d < day]
        if i % a.retrain_every == 0 or not champ.exists():
            ch, hold = train_challenger(feats, s.raw, prev[-1])
            log_decision(s.path("logs", "runs.jsonl"), prev[-1], decide(ch, champ, feats, hold, s.raw))
        res = run_day(day_rows(feats, day), SignalModel.load(champ), s.raw, log_dir)
        print(f"{day}: {res['return']:+.3%} vs SPY {res['hold_return']:+.3%}")
    if run:
        (s.data_root / "logs" / "state.json").write_text(json.dumps({"last_day": str(run[-1])}))


if __name__ == "__main__":
    main()
