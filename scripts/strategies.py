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
