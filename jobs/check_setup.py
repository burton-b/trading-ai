"""Quick health check: keys present (values never printed), one small Alpaca pull, daily data, GPU."""
from __future__ import annotations

import os

import pandas as pd


def main():
    ok = True
    for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY"):
        present = bool(os.environ.get(k, "").strip())
        print(f"{k}: {'set' if present else 'MISSING'}")
        ok &= present
    if ok:
        from tradeai.data.alpaca_pull import fetch
        end = pd.Timestamp.now(tz="UTC").normalize()
        bars = fetch("SPY", (end - pd.Timedelta(days=7)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        print(f"Alpaca SPY 1-min bars, last 7 days: {len(bars)} rows, {bars.index.min()} to {bars.index.max()}")
    try:
        import yfinance as yf
        d = yf.download("^GSPC", period="5d", progress=False)
        print(f"yfinance ^GSPC daily rows (5d): {len(d)}")
    except Exception as e:  # noqa: BLE001
        print("yfinance check failed:", type(e).__name__)
    try:
        import torch
        xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
        print("torch", torch.__version__, "| XPU available:", xpu, "|", torch.xpu.get_device_name(0) if xpu else "")
    except Exception as e:  # noqa: BLE001
        print("torch check failed:", type(e).__name__, e)


if __name__ == "__main__":
    main()
