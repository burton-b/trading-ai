"""Champion vs challenger: replay the held-out days with both and keep the winner."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from tradeai.agent1.model import SignalModel
from tradeai.agent1.session import run_day


def score(model: SignalModel, feats: pd.DataFrame, days: list, cfg: dict) -> float:
    rets = [run_day(feats[feats.index.date == d], model, cfg)["excess"] for d in days]
    rets = np.array(rets)
    return float(rets.mean() / (rets.std() + 1e-9))   # excess-return Sharpe over the holdout


def decide(challenger: SignalModel, champion_path: Path, feats: pd.DataFrame, days: list, cfg: dict,
           min_edge: float = 0.0) -> dict:
    champion_path = Path(champion_path)
    ch_score = score(challenger, feats, days, cfg)
    if champion_path.exists():
        champ = SignalModel.load(champion_path)
        cp_score = score(champ, feats, days, cfg)
    else:
        cp_score = -np.inf
    swap = ch_score > cp_score + min_edge
    if swap:
        if champion_path.exists():
            archive = champion_path.parent.parent / "archive"
            archive.mkdir(parents=True, exist_ok=True)
            shutil.copy(champion_path, archive / f"champion_{pd.Timestamp.now():%Y%m%d_%H%M}.pkl")
        challenger.save(champion_path)
    return {"challenger": ch_score, "champion": None if np.isinf(cp_score) else cp_score, "swapped": bool(swap)}


def log_decision(log_file: Path, as_of, result: dict) -> None:
    with open(log_file, "a") as fh:
        fh.write(json.dumps({"kind": "promote", "as_of": str(as_of), **result}) + "\n")
