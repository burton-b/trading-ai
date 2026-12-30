"""Weekly job: Agent 2 Stage A (best vs worst year) and Stage B (regimes over 70+ years)."""
from __future__ import annotations

from tradeai.agent2.publish import write_regimes
from tradeai.agent2.regimes import walk_forward_labels
from tradeai.agent2.year_compare import compare
from tradeai.config import load_settings
from tradeai.data.store import read_minutes, to_market_time
from tradeai.data.yf_pull import pull_daily


def main():
    s = load_settings()
    a2 = s["agent2"]
    rep = s.path("reports", "x").parent
    bars = to_market_time(read_minutes(s.data_root, "SPY", f"{a2['best_year']}-01-01", f"{a2['worst_year']}-12-31"))
    if not bars.empty:
        res = compare(bars, a2["best_year"], a2["worst_year"])
        res["days"].to_parquet(rep / f"stageA_days_{a2['best_year']}_vs_{a2['worst_year']}.parquet")
        res["summary"].to_csv(rep / f"stageA_summary_{a2['best_year']}_vs_{a2['worst_year']}.csv", index=False)
        print(res["summary"].to_string(index=False))
        print("first 30 min direction held for the day:", res["first30_sign_holds"])
    else:
        print("No minute data for Stage A yet; skipping.")
    daily = pull_daily()
    labels = walk_forward_labels(daily, a2["n_regimes"])
    write_regimes(s, labels)
    print("regime counts:", labels.value_counts().to_dict())


if __name__ == "__main__":
    main()
