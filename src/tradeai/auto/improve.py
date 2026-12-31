"""Self-improvement loop for Agent 1.

Each round tries one change at a time (coordinate search over the knobs below), scores it
walk-forward on the VALIDATION window only, and keeps it only if it beats the current
version. Every trial, kept or not, is logged to reports/fixes.csv (for graphs) and every
kept change to reports/FIXES.md. The confirm window is scored for information only and is
never used to decide. The 2026 lockbox is never touched.

Knobs it learns to favour: ones that improved last time are tried first next round.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import yaml

from tradeai.agent2.publish import read_regimes
from tradeai.auto.evaluate import score, walk_forward
from tradeai.config import load_settings
from tradeai.eval.metrics import deflated_sharpe
from tradeai.data.store import read_minutes, to_market_time
from tradeai.features.build import build

BASELINE = {  # first-run settings, expressed in the fast tester
    "min_hold_bars": 1, "long_threshold": 0.55, "short_threshold": 0.55, "allow_short": True,
    "max_position": 1.0, "label_margin_bps": 0, "horizon_bars": 15, "start_minute": 0,
    "flat_after_minute": 390, "retrain_window_days": 378, "retrain_every_days": 20, "embargo_days": 2,
    "train_stride": 3, "num_leaves": 15, "n_estimators": 200,
}
SPACE = {
    "min_hold_bars": [1, 5, 15, 30, 60, 120],
    "long_threshold": [0.52, 0.55, 0.6, 0.65, 0.7, 0.75],
    "short_threshold": [0.52, 0.55, 0.6, 0.65, 0.7, 0.75],
    "allow_short": [True, False],
    "label_margin_bps": [0, 2, 5, 10, 20],
    "horizon_bars": [5, 15, 30, 60, 120],
    "start_minute": [0, 15, 30, 60],
    "flat_after_minute": [300, 360, 390],
    "retrain_window_days": [126, 252, 378, 504],
    "num_leaves": [7, 15, 31],
}
WHY = {
    "min_hold_bars": "hold trades longer so fees are paid less often",
    "long_threshold": "only buy when the model is more (or less) sure",
    "short_threshold": "only short when the model is more (or less) sure",
    "allow_short": "turn shorting on or off",
    "label_margin_bps": "train it to count only moves bigger than the fees",
    "horizon_bars": "predict a shorter or longer move",
    "start_minute": "skip the noisy first minutes after the open",
    "flat_after_minute": "stop trading earlier in the afternoon",
    "retrain_window_days": "train on more or less recent history",
    "num_leaves": "make the model simpler or more detailed",
}
COLS = ["timestamp", "trial", "round", "knob", "from", "to", "kept", "why",
        "before_val_net", "after_val_net", "before_val_gross", "after_val_gross",
        "before_trades_per_day", "after_trades_per_day", "before_fees_per_day", "after_fees_per_day",
        "before_max_dd", "after_max_dd", "before_sharpe", "after_sharpe",
        "spy_hold_val", "spy_market_hours_val", "beats_spy_hold_val",
        "confirm_net", "confirm_spy_hold", "deflated_sharpe", "minutes"]


def _paths(s):
    rep = s.path("reports", "x").parent
    return rep / "fixes.csv", rep / "FIXES.md", s.path("config", "best.yaml"), s.path("reports", "improve_state.json")


def _log_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLS})


def _md(path: Path, text: str) -> None:
    if not path.exists():
        path.write_text("# Auto fixes log\n\nEvery change the improve loop kept, newest last. "
                        "All numbers are from the validation window, after fees, unless marked confirm.\n")
    with open(path, "a") as fh:
        fh.write(text)


def _pct(x):
    return f"{x * 100:+.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6.0, help="time budget for this run")
    ap.add_argument("--val-start", default="2022-03-01")
    ap.add_argument("--val-end", default="2024-12-31")
    ap.add_argument("--confirm-start", default="2025-01-01")
    ap.add_argument("--confirm-end", default="2025-12-31")
    ap.add_argument("--min-gain", type=float, default=0.10, help="Sharpe gain needed to keep a change")
    a = ap.parse_args()
    t0 = time.time()
    s = load_settings()
    csv_p, md_p, best_p, state_p = _paths(s)
    bars = to_market_time(read_minutes(s.data_root, "SPY"))
    feats = build(bars, read_regimes(s))

    cur = yaml.safe_load(best_p.read_text()) if best_p.exists() else dict(BASELINE)
    state = json.loads(state_p.read_text()) if state_p.exists() else {"trial": 0, "round": 0, "wins": {}}
    cur_score = score(walk_forward(feats, cur, a.val_start, a.val_end, s.raw))
    if state["trial"] == 0:
        conf = score(walk_forward(feats, cur, a.confirm_start, a.confirm_end, s.raw))
        _log_row(csv_p, {"timestamp": datetime.now().isoformat(timespec="seconds"), "trial": 0, "round": 0,
                         "knob": "baseline", "kept": True, "why": "first-run settings",
                         "after_val_net": cur_score["net_return"], "after_val_gross": cur_score["gross_return"],
                         "after_trades_per_day": cur_score["trades_per_day"], "after_fees_per_day": cur_score["fees_per_day"],
                         "after_max_dd": cur_score["max_drawdown"], "after_sharpe": cur_score["sharpe"],
                         "spy_hold_val": cur_score["spy_hold"], "spy_market_hours_val": cur_score["spy_market_hours"],
                         "beats_spy_hold_val": cur_score["net_return"] > cur_score["spy_hold"],
                         "confirm_net": conf.get("net_return"), "confirm_spy_hold": conf.get("spy_hold"),
                         "deflated_sharpe": deflated_sharpe(cur_score["_net"], max(state["trial"], 1))})
        _md(md_p, f"\n## Baseline ({datetime.now():%Y-%m-%d %H:%M})\nFirst-run settings: validation {_pct(cur_score['net_return'])} after fees, "
                  f"{cur_score['trades_per_day']:.1f} trades/day, SPY hold {_pct(cur_score['spy_hold'])}.\n")
    while time.time() - t0 < a.hours * 3600:
        state["round"] += 1
        improved = False
        order = sorted(SPACE, key=lambda k: -state["wins"].get(k, 0))   # learn from past wins
        for knob in order:
            best_val, best_sc = None, cur_score
            for v in SPACE[knob]:
                if v == cur[knob] or time.time() - t0 > a.hours * 3600:
                    continue
                cand = dict(cur, **{knob: v})
                ts = time.time()
                sc = score(walk_forward(feats, cand, a.val_start, a.val_end, s.raw))
                state["trial"] += 1
                keep = sc["objective"] > best_sc["objective"] + a.min_gain
                _log_row(csv_p, {"timestamp": datetime.now().isoformat(timespec="seconds"), "trial": state["trial"],
                                 "round": state["round"], "knob": knob, "from": cur[knob], "to": v, "kept": False,
                                 "why": WHY[knob], "before_val_net": cur_score["net_return"], "after_val_net": sc.get("net_return"),
                                 "before_val_gross": cur_score["gross_return"], "after_val_gross": sc.get("gross_return"),
                                 "before_trades_per_day": cur_score["trades_per_day"], "after_trades_per_day": sc.get("trades_per_day"),
                                 "before_fees_per_day": cur_score["fees_per_day"], "after_fees_per_day": sc.get("fees_per_day"),
                                 "before_max_dd": cur_score["max_drawdown"], "after_max_dd": sc.get("max_drawdown"),
                                 "before_sharpe": cur_score["sharpe"], "after_sharpe": sc.get("sharpe"),
                                 "spy_hold_val": sc.get("spy_hold"), "spy_market_hours_val": sc.get("spy_market_hours"),
                                 "beats_spy_hold_val": sc.get("net_return", -1) > sc.get("spy_hold", 0),
                                 "minutes": round((time.time() - ts) / 60, 1)})
                if keep:
                    best_val, best_sc = v, sc
            if best_val is not None:
                old, old_sc = cur[knob], cur_score
                cur, cur_score = dict(cur, **{knob: best_val}), best_sc
                state["wins"][knob] = state["wins"].get(knob, 0) + 1
                conf = score(walk_forward(feats, cur, a.confirm_start, a.confirm_end, s.raw))
                state["trial"] += 1
                _log_row(csv_p, {"timestamp": datetime.now().isoformat(timespec="seconds"), "trial": state["trial"],
                                 "round": state["round"], "knob": knob, "from": old, "to": best_val, "kept": True,
                                 "why": WHY[knob], "before_val_net": old_sc["net_return"], "after_val_net": cur_score["net_return"],
                                 "before_val_gross": old_sc["gross_return"], "after_val_gross": cur_score["gross_return"],
                                 "before_trades_per_day": old_sc["trades_per_day"], "after_trades_per_day": cur_score["trades_per_day"],
                                 "before_fees_per_day": old_sc["fees_per_day"], "after_fees_per_day": cur_score["fees_per_day"],
                                 "before_max_dd": old_sc["max_drawdown"], "after_max_dd": cur_score["max_drawdown"],
                                 "before_sharpe": old_sc["sharpe"], "after_sharpe": cur_score["sharpe"],
                                 "spy_hold_val": cur_score["spy_hold"], "spy_market_hours_val": cur_score["spy_market_hours"],
                                 "beats_spy_hold_val": cur_score["net_return"] > cur_score["spy_hold"],
                                 "confirm_net": conf.get("net_return"), "confirm_spy_hold": conf.get("spy_hold"),
                         "deflated_sharpe": deflated_sharpe(cur_score["_net"], max(state["trial"], 1))})
                _md(md_p, f"\n## Fix {state['trial']} ({datetime.now():%Y-%m-%d %H:%M}): {knob} {old} -> {best_val}\n"
                          f"Why: {WHY[knob]}.\n"
                          f"- After fees: {_pct(old_sc['net_return'])} -> {_pct(cur_score['net_return'])} (SPY hold {_pct(cur_score['spy_hold'])})\n"
                          f"- Before fees: {_pct(old_sc['gross_return'])} -> {_pct(cur_score['gross_return'])}\n"
                          f"- Trades/day: {old_sc['trades_per_day']:.1f} -> {cur_score['trades_per_day']:.1f}; "
                          f"fees/day {old_sc['fees_per_day'] * 100:.3f}% -> {cur_score['fees_per_day'] * 100:.3f}%\n"
                          f"- Max drawdown: {_pct(old_sc['max_drawdown'])} -> {_pct(cur_score['max_drawdown'])}; "
                          f"Sharpe {old_sc['sharpe']:.2f} -> {cur_score['sharpe']:.2f}\n"
                          f"- Confirm window (2025, not used to decide): {_pct(conf.get('net_return', 0))} vs SPY hold {_pct(conf.get('spy_hold', 0))}\n")
                best_p.write_text(yaml.safe_dump(cur))
                improved = True
                dsr = deflated_sharpe(cur_score["_net"], max(state["trial"], 1))
                state.setdefault("kept", []).append({"trial": state["trial"], "dsr": dsr})
                if (cur_score["net_return"] > cur_score["spy_hold"] and conf.get("net_return", -1) > conf.get("spy_hold", 0)
                        and dsr > 0.95):
                    (csv_p.parent / "MILESTONE.txt").write_text(
                        f"{datetime.now():%Y-%m-%d %H:%M} fix {state['trial']}: beats SPY hold after fees on validation "
                        f"({_pct(cur_score['net_return'])} vs {_pct(cur_score['spy_hold'])}) and confirm "
                        f"({_pct(conf['net_return'])} vs {_pct(conf['spy_hold'])}), deflated Sharpe {dsr:.2f}\n")
            state_p.write_text(json.dumps(state))
        if not improved:
            _md(md_p, f"\n_Round {state['round']} ({datetime.now():%Y-%m-%d %H:%M}): no change beat the current version; stopping for tonight._\n")
            break
    state_p.write_text(json.dumps(state))
    print(json.dumps({"current": cur, "score": {k: v for k, v in cur_score.items() if k != "_net"}}, default=str))


if __name__ == "__main__":
    main()
