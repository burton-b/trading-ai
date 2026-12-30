"""Guards the locked test set. Anything on or after lockbox.test_start is off limits until the final check."""
from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd


class LockboxError(RuntimeError):
    pass


def lock_date(cfg) -> date:
    return pd.Timestamp(cfg["lockbox"]["test_start"]).date()


def assert_before_lock(day, cfg) -> None:
    if pd.Timestamp(day).date() >= lock_date(cfg):
        raise LockboxError(f"{day} is inside the locked test set (from {lock_date(cfg)}). "
                           "Use open_lockbox() for the one final check.")


def open_lockbox(cfg, log_file, reason: str) -> None:
    """Call exactly once, at the end. Every opening is logged so you can count them."""
    with open(log_file, "a") as fh:
        fh.write(json.dumps({"kind": "lockbox_opened", "at": datetime.now().isoformat(), "reason": reason}) + "\n")
