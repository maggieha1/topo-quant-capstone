"""
Runs every portfolio strategy through the same backtest and compares them.

Step 2: equal weight, buy-and-hold, inverse volatility, minimum variance.
(Later steps add stress-aware, graph-aware and topology-aware strategies here.)

Run from the project folder:
  python scripts/run_backtests.py
  python scripts/run_backtests.py --rebalance 21 --cash-rate 0.04
"""
import argparse
import os

import numpy as np
import pandas as pd

from windowing import DATA_PATH
from backtest import RESULTS_DIR, buy_and_hold, equal_weight, run_backtest, self_test, summary_table
import strategies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--rebalance", type=int, default=5, help="trading days between rebalances (5 = weekly)")
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--cash-rate", type=float, default=0.0)
    parser.add_argument("--lookback", type=int, default=126, help="days of history for the covariance (~6 months)")
    parser.add_argument("--max-weight", type=float, default=0.25, help="cap on any single stock")
    args = parser.parse_args()

    log_returns = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    self_test(log_returns, args.start)
    strategies.self_test()
    print("Self-tests passed: backtest engine and min-variance optimizer.")

    min_var = strategies.min_variance(lookback=args.lookback, max_weight=args.max_weight)
    lineup = {
        "equal_weight": equal_weight,
        "buy_and_hold": buy_and_hold,
        "inverse_vol": strategies.inverse_vol(lookback=63),
        "min_variance": min_var,
    }
    kwargs = dict(start=args.start, end=args.end, rebalance_every=args.rebalance,
                  cost_bps=args.cost_bps, cash_rate=args.cash_rate)
    results = [run_backtest(log_returns, fn, name, **kwargs) for name, fn in lineup.items()]
    if min_var.stats["failures"]:
        print(f"WARNING: the optimizer failed {min_var.stats['failures']} time(s); those weeks kept the previous weights.")

    d = results[0].daily.index
    print(f"\nBacktest {d[0].date()} to {d[-1].date()} ({len(d)} trading days) | rebalance every {args.rebalance} days | "
          f"costs {args.cost_bps:g} bps | cash {args.cash_rate:.1%} | covariance lookback {args.lookback} days | "
          f"max weight {args.max_weight:.0%}")
    pd.set_option("display.width", 170)
    print(summary_table(results).to_string())

    print("\n=== Average weight per stock (over all rebalances) ===")
    avg_w = pd.DataFrame({r.name: r.weights.mean() for r in results if r.name != "buy_and_hold"})
    print((avg_w * 100).round(1).astype(str).add("%").to_string())

    mv = next(r for r in results if r.name == "min_variance")
    capped = (mv.weights >= args.max_weight - 1e-4).sum()
    print("\nMin-variance: weeks each stock sat at the cap:",
          ", ".join(f"{t} {c}" for t, c in capped.items() if c > 0) or "none")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame({r.name: r.metrics for r in results}).T.to_csv(os.path.join(RESULTS_DIR, "backtest_summary.csv"))
    pd.DataFrame({r.name: r.daily["equity"] for r in results}).to_csv(os.path.join(RESULTS_DIR, "backtest_equity.csv"))
    mv.weights.to_csv(os.path.join(RESULTS_DIR, "weights_min_variance.csv"))
    print("\nSaved: results/backtest_summary.csv, results/backtest_equity.csv, results/weights_min_variance.csv")


if __name__ == "__main__":
    main()
