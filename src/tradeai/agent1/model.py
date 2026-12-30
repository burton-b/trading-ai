"""Agent 1's signal model: LightGBM classifier on point-in-time features (phase 6 adds a small net)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from tradeai.features.build import FEATURES


class SignalModel:
    def __init__(self, params: dict | None = None):
        self.params = params or {
            "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15,
            "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.8, "verbose": -1,
        }
        self.model = None
        self.trained_through = None

    def fit(self, df: pd.DataFrame) -> "SignalModel":
        import lightgbm as lgb

        d = df.dropna(subset=["label"])
        self.model = lgb.LGBMClassifier(**self.params)
        self.model.fit(d[FEATURES], d["label"].astype(int))
        self.trained_through = d.index.max()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[FEATURES])[:, 1]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> "SignalModel":
        return pickle.loads(Path(path).read_bytes())
