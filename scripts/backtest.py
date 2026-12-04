"""
Leak-free portfolio backtest engine.

How a backtest runs:
  - Every `rebalance_every` trading days, at the CLOSE of day t, the strategy sees returns up to and
    including day t (never later) and returns target weights.
  - Those weights earn the returns of day t+1 onward. Between rebalances, weights drift with prices.
  - Rebalancing costs `cost_bps` basis points per unit of turnover (sum of |weight changes|).
  - Weights must be >= 0 (long-only) and sum to <= 1; anything not invested sits in cash.

A strategy is any function   strategy(past_log_returns: DataFrame, current_weights: ndarray) -> ndarray
where past_log_returns holds only rows up to the decision day, so it cannot see the future.

Run from the project folder:
  python scripts/backtest.py                         # 2023-2025, weekly rebalancing, 10 bps costs
  python scripts/backtest.py --rebalance 21          # monthly rebalancing
"""
import argparse
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from windowing import DATA_PATH, PROJECT_ROOT

TRADING_DAYS = 252
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
Strategy = Callable[[pd.DataFrame, np.ndarray], np.ndarray]


@dataclass
class BacktestResult:
    name: str
    daily: pd.DataFrame                      # per day: gross/net return, cost, equity, invested share, turnover
    weights: pd.DataFrame                    # target weights at each rebalance (indexed by decision date)
    metrics: Dict[str, float] = field(default_factory=dict)


def run_backtest(log_returns: pd.DataFrame, strategy: Strategy, name: str, start: str, end: str = None,
                 rebalance_every: int = 5, cost_bps: float = 10.0, cash_rate: float = 0.0,
                 offset: int = 0) -> BacktestResult:
    """
    log_returns: daily log returns (rows = trading days, columns = assets), as in sp500_log_returns.csv.
    start/end:   first and last day whose returns are earned. The first decision uses data up to the
                 trading day BEFORE `start`.
    cash_rate:   annual return on uninvested cash (0 = cash earns nothing).
    offset:      shifts the rebalancing schedule by this many days (0 .. rebalance_every-1), to test
                 whether results depend on which weekday the strategy happens to trade.
                 The portfolio is always invested from the first day.
    """
    simple = np.expm1(log_returns)                       # log -> simple returns, needed to combine assets
    dates = log_returns.index
    i_start = int(dates.searchsorted(pd.Timestamp(start)))
    i_end = len(dates) - 1 if end is None else int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    if i_start < 1 or i_start > i_end:
        raise ValueError("Need at least one day of history before `start`, and start <= end.")

    n_assets = log_returns.shape[1]
    daily_cash = (1.0 + cash_rate) ** (1.0 / TRADING_DAYS) - 1.0
    w = np.zeros(n_assets)                               # start fully in cash
    equity = 1.0
    rows, weight_rows = [], []

    for i in range(i_start, i_end + 1):
        turnover = cost = 0.0
        if i == i_start or (i - i_start - offset) % rebalance_every == 0:
            past = log_returns.iloc[:i]                   # rows up to day i-1 (the decision day) only
            target = np.asarray(strategy(past, w.copy()), dtype=np.float64)
            if target.shape != (n_assets,) or not np.all(np.isfinite(target)):
                raise ValueError(f"{name}: strategy returned invalid weights {target}")
            if target.min() < -1e-9 or target.sum() > 1 + 1e-6:
                raise ValueError(f"{name}: weights must be >= 0 and sum to <= 1 (got sum {target.sum():.4f})")
            target = np.clip(target, 0.0, None)
            turnover = float(np.abs(target - w).sum())
            cost = turnover * cost_bps / 1e4
            w = target
            weight_rows.append(pd.Series(target, index=log_returns.columns, name=dates[i - 1]))

        r = simple.iloc[i].to_numpy()
        cash_w = 1.0 - w.sum()
        gross = float(w @ r + cash_w * daily_cash)
        net = (1.0 + gross) * (1.0 - cost) - 1.0          # costs are paid when trading, before the day's return
        equity *= 1.0 + net
        rows.append({"date": dates[i], "gross_ret": gross, "cost": cost, "net_ret": net,
                     "equity": equity, "invested": float(w.sum()), "turnover": turnover})
        w = w * (1.0 + r) / (1.0 + gross)                 # weights drift with prices until the next rebalance

    daily = pd.DataFrame(rows).set_index("date")
    weights = pd.DataFrame(weight_rows)
    result = BacktestResult(name, daily, weights)
    result.metrics = compute_metrics(daily, daily_cash)
    return result


def compute_metrics(daily: pd.DataFrame, daily_cash: float = 0.0) -> Dict[str, float]:
    net = daily["net_ret"].to_numpy()
    equity = daily["equity"].to_numpy()
    years = len(net) / TRADING_DAYS
    vol = net.std(ddof=1) * np.sqrt(TRADING_DAYS)
    downside = net[net < 0].std(ddof=1) * np.sqrt(TRADING_DAYS) if (net < 0).sum() > 1 else np.nan
    running_max = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    drawdown = equity / running_max - 1.0
    excess = net.mean() - daily_cash
    return {
        "total_return": equity[-1] - 1.0,
        "cagr": equity[-1] ** (1.0 / years) - 1.0,
        "volatility": vol,
        "sharpe": excess / net.std(ddof=1) * np.sqrt(TRADING_DAYS) if vol > 0 else np.nan,
        "sortino": excess * TRADING_DAYS / downside if downside and downside > 0 else np.nan,
        "max_drawdown": drawdown.min(),
        "worst_day": net.min(),
        "avg_invested": daily["invested"].mean(),
        "turnover_per_year": daily["turnover"].sum() / years,
        "cost_drag": daily["cost"].sum(),
    }


# --------------------------------------------------------------------------- simple strategies
def equal_weight(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
    """1/N in every stock, reset at each rebalance."""
    n = past.shape[1]
    return np.full(n, 1.0 / n)


def buy_and_hold(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
    """Buy 1/N once, then never trade (weights drift with prices)."""
    return current if current.sum() > 0 else np.full(past.shape[1], 1.0 / past.shape[1])


def cash_only(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
    return np.zeros(past.shape[1])


# --------------------------------------------------------------------------- sanity checks
def self_test(log_returns: pd.DataFrame, start: str) -> None:
    """Checks the engine against results that can be computed independently."""
    simple = np.expm1(log_returns)
    period = simple.loc[simple.index >= pd.Timestamp(start)]

    # 1) Daily-rebalanced 1/N with no costs = the plain average of the stocks' simple returns each day
    res = run_backtest(log_returns, equal_weight, "check", start, rebalance_every=1, cost_bps=0)
    assert np.allclose(res.daily["net_ret"].to_numpy(), period.mean(axis=1).to_numpy()), "1/N daily check failed."

    # 2) Buy-and-hold = average of each stock's own growth (no trading after day 1)
    res = run_backtest(log_returns, buy_and_hold, "check", start, cost_bps=0)
    expected = np.exp(log_returns.loc[log_returns.index >= pd.Timestamp(start)].sum()).mean() - 1
    assert np.isclose(res.metrics["total_return"], expected), "Buy-and-hold check failed."

    # 3) Cash only earns exactly the cash rate
    res = run_backtest(log_returns, cash_only, "check", start, cost_bps=10, cash_rate=0.04)
    assert np.isclose(res.daily["equity"].iloc[-1], 1.04 ** (len(res.daily) / TRADING_DAYS)), "Cash check failed."

    # 4) Costs can only lower returns
    free = run_backtest(log_returns, equal_weight, "check", start, cost_bps=0)
    paid = run_backtest(log_returns, equal_weight, "check", start, cost_bps=10)
    assert paid.metrics["total_return"] < free.metrics["total_return"], "Costs did not reduce returns."

    # 5) No look-ahead: each decision sees data up to the day BEFORE the first return it earns
    seen = []
    def spy(past, current):
        seen.append(past.index[-1])
        return equal_weight(past, current)
    res = run_backtest(log_returns, spy, "check", start, rebalance_every=5)
    applied = res.daily.index[::5]
    assert all(s < a for s, a in zip(seen, applied)), "A decision saw data from the day it was applied!"
    nxt = [log_returns.index[log_returns.index.get_loc(s) + 1] for s in seen]
    assert list(nxt) == list(applied), "Decisions are not applied on the very next trading day."


def summary_table(results: List[BacktestResult]) -> pd.DataFrame:
    table = pd.DataFrame({r.name: r.metrics for r in results}).T
    pct = ["total_return", "cagr", "volatility", "max_drawdown", "worst_day", "avg_invested", "cost_drag"]
    out = table.copy()
    for c in pct:
        out[c] = (table[c] * 100).map(lambda v: f"{v:6.1f}%")
    for c in ["sharpe", "sortino", "turnover_per_year"]:
        out[c] = table[c].map(lambda v: f"{v:5.2f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01", help="first day of returns (default: walk-forward test years)")
    parser.add_argument("--end", default=None)
    parser.add_argument("--rebalance", type=int, default=5, help="trading days between rebalances (5 = weekly)")
    parser.add_argument("--cost-bps", type=float, default=10.0, help="cost per unit of turnover, in basis points")
    parser.add_argument("--cash-rate", type=float, default=0.0, help="annual return on cash, e.g. 0.04")
    args = parser.parse_args()

    log_returns = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    self_test(log_returns, args.start)
    print("Engine self-test passed (1/N, buy-and-hold, cash, costs, no look-ahead).")

    kwargs = dict(start=args.start, end=args.end, rebalance_every=args.rebalance,
                  cost_bps=args.cost_bps, cash_rate=args.cash_rate)
    results = [
        run_backtest(log_returns, equal_weight, "equal_weight", **kwargs),
        run_backtest(log_returns, buy_and_hold, "buy_and_hold", **kwargs),
    ]
    d = results[0].daily.index
    print(f"\nBacktest {d[0].date()} to {d[-1].date()} ({len(d)} trading days) | rebalance every "
          f"{args.rebalance} days | costs {args.cost_bps:g} bps | cash rate {args.cash_rate:.1%}")
    pd.set_option("display.width", 160)
    print(summary_table(results).to_string())

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame({r.name: r.metrics for r in results}).T.to_csv(os.path.join(RESULTS_DIR, "backtest_summary.csv"))
    pd.DataFrame({r.name: r.daily["equity"] for r in results}).to_csv(os.path.join(RESULTS_DIR, "backtest_equity.csv"))
    print("\nSaved: results/backtest_summary.csv and results/backtest_equity.csv")


if __name__ == "__main__":
    main()
