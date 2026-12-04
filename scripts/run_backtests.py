"""
Runs every portfolio strategy through the same backtest and compares them.

Step 2: equal weight, buy-and-hold, inverse volatility, minimum variance.
Step 3: stress-aware overlays on equal weight, one per out-of-sample signal from make_predictions.py.
(Step 4 adds graph-aware and topology-aware strategies.)

Run from the project folder:
  python scripts/run_backtests.py
  python scripts/run_backtests.py --cash-rate 0.045          # cash earns ~4.5% a year
  python scripts/run_backtests.py --defensive minvar          # in alarm weeks, hold min-variance instead of 1/N
  python scripts/run_backtests.py --offsets 0 1 2 3 4         # robustness: shift the weekly schedule
"""
import argparse
import os

import numpy as np
import pandas as pd

from windowing import DATA_PATH, PROJECT_ROOT

PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "results", "oos_predictions.csv")  # written by make_predictions.py
from backtest import RESULTS_DIR, buy_and_hold, equal_weight, run_backtest, self_test, summary_table
import strategies
from strategies import load_alarms, stress_overlay


def robustness_check(log_returns: pd.DataFrame, args, min_var) -> None:
    """Reruns equal weight and every stress overlay with the weekly schedule shifted by each offset."""
    rows = []
    for offset in args.offsets:
        kwargs = dict(start=args.start, end=args.end, rebalance_every=args.rebalance,
                      cost_bps=args.cost_bps, cash_rate=args.cash_rate, offset=offset)
        base = run_backtest(log_returns, equal_weight, "equal_weight", **kwargs)
        defensive = min_var if args.defensive == "minvar" else None
        for signal, alarm in load_alarms(PREDICTIONS_PATH).items():
            r = run_backtest(log_returns, stress_overlay(equal_weight, alarm, args.alarm_exposure, defensive),
                             f"stress_{signal}", **kwargs)
            rows.append({"strategy": r.name, "offset": offset,
                         "d_sharpe": r.metrics["sharpe"] - base.metrics["sharpe"],
                         "d_max_drawdown_%": 100 * (r.metrics["max_drawdown"] - base.metrics["max_drawdown"]),
                         "base_sharpe": base.metrics["sharpe"]})
    df = pd.DataFrame(rows)
    print(f"\n=== Robustness: weekly schedule shifted by {args.offsets} days ===")
    print("d_sharpe for each offset (overlay minus equal weight on the same schedule):")
    print(df.pivot(index="strategy", columns="offset", values="d_sharpe").round(3).to_string())
    print("\nd_max_drawdown_% for each offset (positive = shallower worst loss):")
    print(df.pivot(index="strategy", columns="offset", values="d_max_drawdown_%").round(2).to_string())
    summary = df.groupby("strategy").agg(
        mean_d_sharpe=("d_sharpe", "mean"), min_d_sharpe=("d_sharpe", "min"),
        helps_sharpe=("d_sharpe", lambda v: f"{int((v > 0).sum())}/{len(v)}"),
        mean_d_drawdown=("d_max_drawdown_%", "mean"),
        helps_drawdown=("d_max_drawdown_%", lambda v: f"{int((v > 0).sum())}/{len(v)}"))
    print("\nSummary across schedules:")
    print(summary.round(3).sort_values("mean_d_sharpe", ascending=False).to_string())
    print("  Robust = helps on every schedule. Helps on only some = the result depends on timing luck.")
    df.to_csv(os.path.join(RESULTS_DIR, "stress_overlay_robustness.csv"), index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--rebalance", type=int, default=5, help="trading days between rebalances (5 = weekly)")
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--cash-rate", type=float, default=0.0)
    parser.add_argument("--lookback", type=int, default=126, help="days of history for the covariance (~6 months)")
    parser.add_argument("--max-weight", type=float, default=0.25, help="cap on any single stock")
    parser.add_argument("--alarm-exposure", type=float, default=0.5, help="share invested during alarm weeks")
    parser.add_argument("--defensive", choices=["none", "minvar"], default="none",
                        help="what to hold during alarm weeks (scaled by --alarm-exposure)")
    parser.add_argument("--offsets", type=int, nargs="+", default=[0],
                        help="rebalancing schedule shifts to test (e.g. 0 1 2 3 4); the main table uses the first")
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
    overlays = {}
    if os.path.exists(PREDICTIONS_PATH):
        defensive = min_var if args.defensive == "minvar" else None
        for signal, alarm in load_alarms(PREDICTIONS_PATH).items():
            overlays[f"stress_{signal}"] = stress_overlay(equal_weight, alarm, args.alarm_exposure, defensive)
        lineup.update(overlays)
    else:
        print("Note: no results/oos_predictions.csv yet, so stress-aware strategies are skipped. "
              "Run: python scripts/make_predictions.py")

    kwargs = dict(start=args.start, end=args.end, rebalance_every=args.rebalance,
                  cost_bps=args.cost_bps, cash_rate=args.cash_rate, offset=args.offsets[0])
    results = [run_backtest(log_returns, fn, name, **kwargs) for name, fn in lineup.items()]
    if min_var.stats["failures"]:
        print(f"WARNING: the optimizer failed {min_var.stats['failures']} time(s); those weeks kept the previous weights.")

    d = results[0].daily.index
    print(f"\nBacktest {d[0].date()} to {d[-1].date()} ({len(d)} trading days) | rebalance every {args.rebalance} days | "
          f"costs {args.cost_bps:g} bps | cash {args.cash_rate:.1%} | covariance lookback {args.lookback} days | "
          f"max weight {args.max_weight:.0%}")
    pd.set_option("display.width", 170)
    print(summary_table(results).to_string())

    if overlays:
        base = next(r for r in results if r.name == "equal_weight")
        print(f"\n=== Stress overlays vs. equal weight (alarm weeks: {args.alarm_exposure:.0%} invested"
              f"{', in min-variance' if args.defensive == 'minvar' else ''}) ===")
        rows = []
        for r in results:
            if r.name not in overlays:
                continue
            st = overlays[r.name].stats
            rows.append({"strategy": r.name, "alarm_weeks": f"{st['alarms']}/{st['decisions']}",
                         "d_sharpe": r.metrics["sharpe"] - base.metrics["sharpe"],
                         "d_cagr_%": 100 * (r.metrics["cagr"] - base.metrics["cagr"]),
                         "d_max_drawdown_%": 100 * (r.metrics["max_drawdown"] - base.metrics["max_drawdown"]),
                         "d_volatility_%": 100 * (r.metrics["volatility"] - base.metrics["volatility"]),
                         "weeks_without_forecast": st["missing"]})
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        print("  (positive d_max_drawdown = a shallower worst loss; the oracle cheats and only shows the ceiling)")

    print("\n=== Average weight per stock (over all rebalances) ===")
    avg_w = pd.DataFrame({r.name: r.weights.mean() for r in results if r.name in ("equal_weight", "inverse_vol", "min_variance")})
    print((avg_w * 100).round(1).astype(str).add("%").to_string())

    mv = next(r for r in results if r.name == "min_variance")
    capped = (mv.weights >= args.max_weight - 1e-4).sum()
    print("\nMin-variance: weeks each stock sat at the cap:",
          ", ".join(f"{t} {c}" for t, c in capped.items() if c > 0) or "none")

    if overlays and len(args.offsets) > 1:
        robustness_check(log_returns, args, min_var)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame({r.name: r.metrics for r in results}).T.to_csv(os.path.join(RESULTS_DIR, "backtest_summary.csv"))
    pd.DataFrame({r.name: r.daily["equity"] for r in results}).to_csv(os.path.join(RESULTS_DIR, "backtest_equity.csv"))
    mv.weights.to_csv(os.path.join(RESULTS_DIR, "weights_min_variance.csv"))
    print("\nSaved: results/backtest_summary.csv, results/backtest_equity.csv, results/weights_min_variance.csv")


if __name__ == "__main__":
    main()
