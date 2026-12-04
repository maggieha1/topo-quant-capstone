"""
Portfolio strategies for backtest.py.

Each strategy is a function  strategy(past_log_returns, current_weights) -> target weights,
where past_log_returns contains only data up to the decision day.

Step 2 (baselines):
  inverse_vol(lookback)                 weight each stock by 1 / its recent volatility
  min_variance(lookback, max_weight)    the long-only portfolio with the lowest predicted variance,
                                        solved with cvxpy on a shrunk covariance matrix
"""
from typing import Callable, Optional

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

Strategy = Callable[[pd.DataFrame, np.ndarray], np.ndarray]


def estimate_covariance(past: pd.DataFrame, lookback: int) -> np.ndarray:
    """
    Covariance of daily simple returns over the last `lookback` days, with Ledoit-Wolf shrinkage.
    Shrinkage pulls the noisy sample estimate toward a simple target; with ~126 days and 10 stocks
    the raw sample covariance is noisy enough to produce extreme, unstable weights.
    """
    window = np.expm1(past.iloc[-lookback:]).to_numpy()
    return LedoitWolf().fit(window).covariance_


def solve_min_variance(cov: np.ndarray, max_weight: float = 1.0) -> Optional[np.ndarray]:
    """minimize w' cov w  subject to  sum(w) = 1, 0 <= w <= max_weight. Returns None if the solver fails."""
    n = cov.shape[0]
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"max_weight {max_weight} is too small to be fully invested in {n} assets.")
    w = cp.Variable(n)
    problem = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))),
                         [cp.sum(w) == 1, w >= 0, w <= max_weight])
    try:
        problem.solve()
    except cp.error.SolverError:
        return None
    if w.value is None or problem.status not in ("optimal", "optimal_inaccurate"):
        return None
    weights = np.clip(w.value, 0.0, max_weight)
    return weights / weights.sum()


def inverse_vol(lookback: int = 63) -> Strategy:
    """Weights proportional to 1 / volatility: calmer stocks get more weight. Ignores correlations."""
    def strategy(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
        vol = np.expm1(past.iloc[-lookback:]).std().to_numpy()
        inv = 1.0 / np.maximum(vol, 1e-8)
        return inv / inv.sum()
    return strategy


def min_variance(lookback: int = 126, max_weight: float = 0.25) -> Strategy:
    """
    Long-only minimum-variance portfolio. Uses correlations as well as volatilities, so it favours
    stocks that are calm AND that diversify each other. max_weight caps any single stock.
    Falls back to the current weights (no trade) if the solver ever fails.
    """
    stats = {"failures": 0}

    def strategy(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
        weights = solve_min_variance(estimate_covariance(past, lookback), max_weight)
        if weights is None:
            stats["failures"] += 1
            return current if current.sum() > 0 else np.full(past.shape[1], 1.0 / past.shape[1])
        return weights

    strategy.stats = stats
    return strategy


def self_test() -> None:
    """Checks the optimizer against cases with known answers."""
    # 1) Uncorrelated assets: min-variance weights are proportional to 1 / variance
    var = np.array([1.0, 2.0, 4.0, 8.0])
    w = solve_min_variance(np.diag(var))
    expected = (1 / var) / (1 / var).sum()
    assert np.allclose(w, expected, atol=1e-4), f"Diagonal check failed: {w} vs {expected}"

    # 2) The weight cap binds: the calmest asset is held at exactly the cap
    w = solve_min_variance(np.diag(var), max_weight=0.4)
    assert np.isclose(w[0], 0.4, atol=1e-4) and np.all(w <= 0.4 + 1e-6), f"Cap check failed: {w}"

    # 3) Constraints always hold, and the result beats equal weight on predicted variance
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 10))
    cov = np.cov(a @ rng.standard_normal((10, 10)), rowvar=False)
    w = solve_min_variance(cov, max_weight=0.25)
    eq = np.full(10, 0.1)
    assert np.isclose(w.sum(), 1) and w.min() >= -1e-8 and w.max() <= 0.25 + 1e-6, "Constraint check failed."
    assert w @ cov @ w <= eq @ cov @ eq + 1e-12, "Min-variance is riskier than equal weight in-sample."


# --------------------------------------------------------------------------- Step 3: stress-aware
def load_alarms(path: str) -> dict:
    """
    Reads results/oos_predictions.csv and returns {signal name: Series(date -> alarm bool)}.
    Also adds 'oracle_perfect_foresight', whose alarm is the TRUE stress label. It cheats on purpose:
    it shows the most a perfect stress forecast could add, and it is not a tradable strategy.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    alarms = {name: g.set_index("date")["alarm"].astype(bool).sort_index() for name, g in df.groupby("signal")}
    first = df["signal"].iloc[0]
    alarms["oracle_perfect_foresight"] = df[df["signal"] == first].set_index("date")["stress"].astype(bool).sort_index()
    return alarms


def stress_overlay(base: Strategy, alarms: pd.Series, exposure_on_alarm: float = 0.5,
                   defensive: Optional[Strategy] = None) -> Strategy:
    """
    Holds `base` normally. When the signal's alarm is on at the decision date, holds `defensive`
    instead (if given) and scales exposure to `exposure_on_alarm`, keeping the rest in cash.
    The alarm for date t forecasts stress over t+1..t+5: exactly the week the new weights are held.
    """
    stats = {"decisions": 0, "alarms": 0, "missing": 0}

    def strategy(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
        t = past.index[-1]                     # the decision day: the last day the strategy can see
        stats["decisions"] += 1
        if t in alarms.index:
            on = bool(alarms.loc[t])
        else:
            on = False                         # no forecast for this day (e.g. the last week of 2025)
            stats["missing"] += 1
        if not on:
            return base(past, current)
        stats["alarms"] += 1
        weights = (defensive or base)(past, current)
        return weights * exposure_on_alarm

    strategy.stats = stats
    return strategy


# --------------------------------------------------------------------------- Step 4: graph-aware
def graph_centrality(lookback: int = 63, threshold: float = 0.3) -> Strategy:
    """
    Builds the same kind of correlation graph as graph_edges.py (|rho| >= threshold) over the last
    `lookback` days. A stock's "strength" is the sum of |rho| over its edges: how tightly it is tied
    to the rest. Weights are proportional to 1 / (1 + strength), so redundant, highly connected
    stocks get less and isolated stocks (natural diversifiers) get more.
    """
    def strategy(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
        corr = np.nan_to_num(np.corrcoef(past.iloc[-lookback:].to_numpy(), rowvar=False))
        np.fill_diagonal(corr, 0.0)
        strength = np.where(np.abs(corr) >= threshold, np.abs(corr), 0.0).sum(axis=1)
        raw = 1.0 / (1.0 + strength)
        return raw / raw.sum()
    return strategy


def hrp_weights(cov: np.ndarray) -> np.ndarray:
    """
    Hierarchical Risk Parity (Lopez de Prado, 2016):
      1. turn correlations into distances, sqrt((1 - rho) / 2), and cluster the stocks (a tree)
      2. order stocks so similar ones sit next to each other
      3. split the ordered list in halves again and again, giving each half weight in inverse
         proportion to its risk
    No matrix inversion, so it is much less sensitive to estimation noise than min-variance.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    std = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, None))
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="single"))

    def cluster_var(idx):
        sub = cov[np.ix_(idx, idx)]
        ivp = 1.0 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    w = np.ones(len(cov))
    clusters = [list(order)]
    while clusters:
        clusters = [c[i:j] for c in clusters for i, j in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for k in range(0, len(clusters), 2):
            left, right = clusters[k], clusters[k + 1]
            v_left, v_right = cluster_var(left), cluster_var(right)
            alpha = 1.0 - v_left / (v_left + v_right)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
    return w / w.sum()


def hrp(lookback: int = 126) -> Strategy:
    """Hierarchical Risk Parity on the Ledoit-Wolf covariance of the last `lookback` days."""
    def strategy(past: pd.DataFrame, current: np.ndarray) -> np.ndarray:
        return hrp_weights(estimate_covariance(past, lookback))
    return strategy


# --------------------------------------------------------------------------- Step 4: topology-aware
def rolling_alarm(series: pd.Series, window: int = 504, quantile: float = 0.85, min_history: int = 126) -> pd.Series:
    """
    Alarm on date t when series[t] exceeds the `quantile` of its own PAST values (the previous
    `window` dates, excluding t). Uses only information available at t. No alarm until
    `min_history` past values exist.
    """
    past_q = series.shift(1).rolling(window, min_periods=min_history).quantile(quantile)
    return (series > past_q).fillna(False)


def vol5_series(log_returns: pd.DataFrame) -> pd.Series:
    """5-day volatility of the equal-weighted basket, known at the close of each day."""
    basket = np.expm1(log_returns).mean(axis=1)
    return basket.rolling(5).std(ddof=0)


def topology_series(summary_path: str, feature: str = "h1_max_life") -> pd.Series:
    """One topology summary feature per window, indexed by the window's END date (known at that close)."""
    import torch  # imported here so the rest of the backtest does not need PyTorch
    payload = torch.load(summary_path, weights_only=False)
    names = payload["feature_names"]
    if feature not in names:
        raise ValueError(f"Unknown feature {feature}; choose from {names}")
    values = payload["features"][:, names.index(feature)].numpy()
    return pd.Series(values, index=pd.to_datetime(payload["end_dates"]), name=feature)


def self_test_step4() -> None:
    # HRP: two uncorrelated groups with identical risk -> each group gets half the weight
    block = np.array([[1.0, 0.9], [0.9, 1.0]])
    cov = np.block([[block, np.zeros((2, 2))], [np.zeros((2, 2)), block]]) * 1e-4
    w = hrp_weights(cov)
    assert np.isclose(w.sum(), 1) and np.all(w > 0), "HRP weights invalid."
    assert np.isclose(w[:2].sum(), 0.5, atol=1e-6), f"HRP group check failed: {w}"
    # HRP: an asset with 4x the variance gets less weight
    w = hrp_weights(np.diag([1.0, 4.0]) * 1e-4)
    assert np.isclose(w[0], 0.8), f"HRP inverse-variance check failed: {w}"
    # rolling_alarm never looks at the current value when setting its threshold
    s = pd.Series(np.r_[np.ones(200), 100.0], index=pd.bdate_range("2020-01-01", periods=201))
    a = rolling_alarm(s, window=100, min_history=50)
    assert a.iloc[-1] and not a.iloc[:-1].any(), "rolling_alarm check failed."
