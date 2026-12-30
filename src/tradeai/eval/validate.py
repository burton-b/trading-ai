"""Purged, embargoed walk-forward splits so training never overlaps the days it's tested on."""
from __future__ import annotations


def walk_forward(days: list, train_days: int, test_days: int, embargo: int = 2, step: int | None = None):
    """Yields (train_days, test_days) lists. A gap of `embargo` days separates them,
    and the label horizon is intraday, so purging the gap removes any overlap."""
    step = step or test_days
    i = train_days + embargo
    while i + test_days <= len(days):
        yield days[i - embargo - train_days:i - embargo], days[i:i + test_days]
        i += step
