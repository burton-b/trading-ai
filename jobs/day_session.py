"""Market-hours job: replay the day after the last one Agent 1 traded, with the current champion."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import day_rows, load_features  # noqa: E402

from tradeai.agent1.model import SignalModel
from tradeai.agent1.session import run_day
from tradeai.eval.lockbox import assert_before_lock
from tradeai.replay.calendar import trading_days


def next_day(s, days):
    state = s.data_root / "logs" / "state.json"
    last = json.loads(state.read_text())["last_day"] if state.exists() else None
    todo = [d for d in days if last is None or str(d) > last]
    return todo[0] if todo else None


def main():
    s, feats = load_features()
    champ = s.data_root / "models" / "champion" / "model.pkl"
    if not champ.exists():
        raise SystemExit("No champion model yet. Run jobs/nightly.py (or jobs/backfill.py) first.")
    day = next_day(s, trading_days(feats))
    if day is None:
        print("Caught up: no new day to replay.")
        return
    assert_before_lock(day, s.raw)
    log_dir = s.path("logs", "trades", "x").parent
    res = run_day(day_rows(feats, day), SignalModel.load(champ), s.raw, log_dir)
    (s.data_root / "logs" / "state.json").write_text(json.dumps({"last_day": str(day)}))
    print(f"{day}: return {res['return']:+.3%}, SPY {res['hold_return']:+.3%}, trades {res['trades']}")


if __name__ == "__main__":
    main()
