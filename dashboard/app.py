"""Writes reports/dashboard.html: Agent 1's equity vs holding SPY, recent swaps, regime counts."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from tradeai.config import load_settings
from tradeai.eval.metrics import summary


def main():
    s = load_settings()
    runs = s.data_root / "logs" / "runs.jsonl"
    rows = [json.loads(l) for l in runs.read_text().splitlines()] if runs.exists() else []
    days = pd.DataFrame([r for r in rows if r["kind"] == "day"])
    promos = [r for r in rows if r["kind"] == "promote"][-10:]
    parts = ["<h1>tradeai dashboard</h1>"]
    if not days.empty:
        days = days.drop_duplicates("day", keep="last").sort_values("day")
        r, b = days["return"].astype(float), days["hold_return"].astype(float)
        m = summary(r, b)
        parts.append("<h2>Agent 1 vs holding SPY</h2><ul>" + "".join(
            f"<li>{html.escape(k)}: {html.escape(f'{v:.4f}' if isinstance(v, float) else str(v))}</li>" for k, v in m.items()) + "</ul>")
        eq = pd.DataFrame({"agent1": np.cumprod(1 + r.values), "spy": np.cumprod(1 + b.values)}, index=days["day"])
        parts.append(eq.tail(30).to_html(float_format="%.4f"))
    parts.append("<h2>Last swap decisions</h2><pre>" + html.escape("\n".join(json.dumps(p) for p in promos)) + "</pre>")
    out = s.path("reports", "dashboard.html")
    out.write_text("<meta charset=utf-8><body style='font-family:sans-serif;max-width:900px;margin:auto'>" + "".join(parts))
    print(out)


if __name__ == "__main__":
    main()
