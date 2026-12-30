"""Phase 6: your own small neural net, trained on the Intel Arc A750 through PyTorch XPU.

Kept as a stub until LightGBM is working end to end. It only replaces LightGBM if it wins
on held-out days. Install torch from the XPU index (see pyproject.toml).
"""
from __future__ import annotations


def device():
    import torch

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def build_tcn(n_features: int, hidden: int = 64):
    """A tiny temporal CNN: input (batch, features, window) -> probability price rises."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv1d(n_features, hidden, 5, padding=2), nn.ReLU(),
        nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(hidden, 1), nn.Sigmoid(),
    )
