"""
Final figures for the README. Reruns the backtests it needs (so it never depends on whichever
run_backtests.py call happened last) and saves:

  results/equity_curves.png           growth of $1 and drawdown, 2023-2025, for the key strategies
  results/robustness_two_periods.png  each strategy's gain over equal weight in 2023-2025 and
                                      2021-2022, averaged over 5 rebalancing schedules (range = min to max)
  results/robustness_two_periods.csv  the numbers behind the second figure

Run from the project folder (about a minute):
  python scripts/plot_results.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # never opens a window
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from windowing import DATA_PATH
from backtest import RESULTS_DIR, run_backtest
from run_backtests import build_lineup

# Reference palette (validated: categorical slots 1-3 pass the CVD checks; lines are direct-labelled
# because orange and aqua sit below 3:1 contrast on white). Text never wears a series colour.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8c8c8c"

PERIODS = {"2023-2025": ("2023-01-01", None, 0.045), "2021-2022": ("2021-09-01", "2022-12-31", 0.02)}
EQUITY_LINES = [  # (strategy, label, colour, linestyle)
    ("equal_weight", "Equal weight (benchmark)", NEUTRAL, "-"),
    ("alarm_vol5_rolling", "Volatility alarm", BLUE, "-"),
    ("stress_tgnn_summary", "GNN + topology alarm", ORANGE, "-"),
    ("alarm_topo_h1_max_life", "Topology (H1 loop) alarm", AQUA, "-"),
    ("stress_oracle_perfect_foresight", "Perfect foresight (not tradable)", INK2, ":"),
]
LABELS = {
    "buy_and_hold": "Buy and hold", "inverse_vol": "Inverse volatility", "min_variance": "Minimum variance",
    "graph_centrality": "Graph centrality", "hrp": "Hierarchical risk parity",
    "alarm_vol5_rolling": "Volatility alarm (rolling)", "alarm_topo_h1_max_life": "Topology alarm (H1 loop)",
    "stress_vol5_rule": "Vol-rule forecast", "stress_vol_logistic": "Logistic forecast",
    "stress_tgnn_no_topo": "GNN forecast", "stress_tgnn_summary": "GNN + topology forecast",
    "stress_oracle_perfect_foresight": "Perfect foresight (not tradable)",
}


def style(ax, title=None):
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def lineup_args():
    return argparse.Namespace(lookback=126, max_weight=0.25, alarm_exposure=0.5,
                              defensive="none", topo_feature="h1_max_life")


def equity_figure(log_returns: pd.DataFrame, path: str) -> None:
    start, end, cash = PERIODS["2023-2025"]
    lineup, _, _ = build_lineup(lineup_args(), log_returns)
    kwargs = dict(start=start, end=end, rebalance_every=5, cost_bps=10, cash_rate=cash, offset=0)
    curves = {name: run_backtest(log_returns, lineup[name], name, **kwargs).daily["equity"]
              for name, *_ in EQUITY_LINES if name in lineup}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for name, label, color, ls in EQUITY_LINES:
        if name not in curves:
            continue
        eq = curves[name]
        dd = eq / eq.cummax() - 1
        lw = 2.4 if name == "alarm_vol5_rolling" else 1.8
        ax1.plot(eq.index, eq.values, color=color, linestyle=ls, linewidth=lw, label=label)
        ax2.plot(dd.index, dd.values * 100, color=color, linestyle=ls, linewidth=lw)

    # Direct labels at the right end, nudged apart so they never overlap
    ends = sorted(((curves[n].iloc[-1], lab) for n, lab, *_ in EQUITY_LINES if n in curves), key=lambda t: t[0])
    span = ax1.get_ylim()[1] - ax1.get_ylim()[0]
    placed = []
    for y, lab in ends:
        y_text = max([y] + [p + 0.045 * span for p in placed[-1:]])
        placed.append(y_text)
        ax1.annotate(f"{lab}  {y:.2f}", (curves[next(n for n, l, *_ in EQUITY_LINES if l == lab)].index[-1], y),
                     xytext=(curves["equal_weight"].index[-1], y_text), textcoords="data",
                     xycoords="data", fontsize=8.5, color=INK, va="center",
                     annotation_clip=False)
    shock = (pd.Timestamp("2025-04-02"), pd.Timestamp("2025-04-09"))
    for ax in (ax1, ax2):
        ax.axvspan(*shock, color=GRID, alpha=0.9, zorder=0)
    ax1.annotate("April 2025\ntariff shock", (shock[0], ax1.get_ylim()[1]), xytext=(-6, -4),
                 textcoords="offset points", ha="right", va="top", fontsize=8.5, color=INK2)

    ax1.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    ax1.set_ylabel("Growth of $1", color=INK2)
    ax2.set_ylabel("Drawdown (%)", color=INK2)
    style(ax1, "Growth of $1, 2023-2025 (weekly rebalancing, 10 bps costs, cash at 4.5%)")
    style(ax2, "Drawdown from the previous peak")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.tight_layout()
    fig.subplots_adjust(right=0.78)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def robustness_table(log_returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, (start, end, cash) in PERIODS.items():
        for offset in range(5):
            lineup, _, _ = build_lineup(lineup_args(), log_returns)
            kwargs = dict(start=start, end=end, rebalance_every=5, cost_bps=10, cash_rate=cash, offset=offset)
            base = run_backtest(log_returns, lineup.pop("equal_weight"), "equal_weight", **kwargs)
            for name, fn in lineup.items():
                if period == "2021-2022" and name.startswith("stress_"):
                    continue  # model forecasts only exist for 2023-2025
                r = run_backtest(log_returns, fn, name, **kwargs)
                rows.append({"period": period, "strategy": name, "offset": offset,
                             "d_sharpe": r.metrics["sharpe"] - base.metrics["sharpe"],
                             "d_max_drawdown_pct": 100 * (r.metrics["max_drawdown"] - base.metrics["max_drawdown"])})
    return pd.DataFrame(rows)


def robustness_figure(df: pd.DataFrame, path: str) -> None:
    agg = df.groupby(["strategy", "period"]).agg(mean_s=("d_sharpe", "mean"), lo_s=("d_sharpe", "min"),
                                                 hi_s=("d_sharpe", "max"), mean_d=("d_max_drawdown_pct", "mean"),
                                                 lo_d=("d_max_drawdown_pct", "min"), hi_d=("d_max_drawdown_pct", "max"))
    order = (agg.xs("2023-2025", level="period")["mean_s"].sort_values().index.tolist())
    colors = {"2023-2025": BLUE, "2021-2022": ORANGE}
    markers = {"2023-2025": "o", "2021-2022": "s"}
    offsets_y = {"2023-2025": 0.17, "2021-2022": -0.17}

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(order) + 1.8), sharey=True)
    for ax, (m, lo, hi, title) in zip(axes, [("mean_s", "lo_s", "hi_s", "Sharpe ratio vs. equal weight"),
                                             ("mean_d", "lo_d", "hi_d", "Max drawdown vs. equal weight (points; + = shallower)")]):
        ax.axvline(0, color=INK2, linewidth=1)
        for period in PERIODS:
            for y, strat in enumerate(order):
                if (strat, period) not in agg.index:
                    continue
                r = agg.loc[(strat, period)]
                yy = y + offsets_y[period]
                ax.plot([r[lo], r[hi]], [yy, yy], color=colors[period], linewidth=2, alpha=0.45, solid_capstyle="round")
                ax.plot(r[m], yy, marker=markers[period], color=colors[period], markersize=7,
                        markeredgecolor="white", markeredgewidth=1.5, linestyle="none",
                        label=period if y == 0 else None)
        style(ax, title)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([LABELS.get(s, s) for s in order], color=INK, fontsize=9)
    handles = [plt.Line2D([], [], marker=markers[p], color=colors[p], linestyle="none", markersize=7,
                          label=f"{p} (marker = mean, bar = range over 5 schedules)") for p in PERIODS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    log_returns = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    eq_path = os.path.join(RESULTS_DIR, "equity_curves.png")
    equity_figure(log_returns, eq_path)
    print(f"Saved {eq_path}")

    df = robustness_table(log_returns)
    csv_path = os.path.join(RESULTS_DIR, "robustness_two_periods.csv")
    df.to_csv(csv_path, index=False)
    rob_path = os.path.join(RESULTS_DIR, "robustness_two_periods.png")
    robustness_figure(df, rob_path)
    print(f"Saved {rob_path} and {csv_path}")

    summary = df.groupby(["strategy", "period"]).agg(
        mean_d_sharpe=("d_sharpe", "mean"),
        helps_sharpe=("d_sharpe", lambda v: f"{int((v > 0).sum())}/{len(v)}"),
        mean_d_drawdown=("d_max_drawdown_pct", "mean"),
        helps_drawdown=("d_max_drawdown_pct", lambda v: f"{int((v > 0).sum())}/{len(v)}")).round(3)
    pd.set_option("display.width", 160)
    print("\n=== Gain over equal weight, averaged over 5 rebalancing schedules ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
