"""
Topology summary features computed on differently scaled point clouds, to test WHY topology
did not help: does per-stock Z-scoring throw away the information that matters?

For each 30-day window (30 days x 10 stocks), the point cloud is scaled three ways before the
same persistent homology and the same 8 summary statistics (build_topo_summary.py):

  zscore   each stock to mean 0, std 1 within the window   (the original pipeline)
  global   the whole window divided by ONE number, its overall standard deviation:
           keeps which stocks are more volatile, removes the overall volatility level
  raw      no scaling at all: keeps the volatility level

Saves data/topo_summary_global.pt and data/topo_summary_raw.pt (same layout as topo_summary.pt).
The zscore version is recomputed and checked against data/topo_summary.pt.

Run from the project folder (under a minute):
  python scripts/build_topo_variants.py
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from windowing import DATA_PATH, PROJECT_ROOT, create_sliding_windows
from point_cloud import compute_distance_matrix, window_to_point_cloud
from topology import extract_persistence_diagrams
from build_topo_summary import SUMMARY_FEATURE_NAMES, SUMMARY_PATH, summarize_diagrams

VARIANT_PATHS = {
    "zscore": SUMMARY_PATH,
    "global": os.path.join(PROJECT_ROOT, "data", "topo_summary_global.pt"),
    "raw": os.path.join(PROJECT_ROOT, "data", "topo_summary_raw.pt"),
}


def scale_window(window: np.ndarray, variant: str) -> np.ndarray:
    w = window.astype(np.float64)
    if variant == "zscore":
        return window_to_point_cloud(w)
    if variant == "global":
        centered = w - w.mean(axis=0, keepdims=True)   # translation does not change any distance
        return centered / (centered.std() + 1e-12)
    if variant == "raw":
        return w - w.mean(axis=0, keepdims=True)
    raise ValueError(variant)


def main() -> None:
    df_returns = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    windows, end_dates = create_sliding_windows(df_returns, window_size=30, step_size=1)
    dates = [d.strftime("%Y-%m-%d") for d in end_dates]

    feats = {}
    for variant in VARIANT_PATHS:
        start = time.time()
        feats[variant] = np.stack([
            summarize_diagrams(extract_persistence_diagrams(compute_distance_matrix(scale_window(w, variant))))
            for w in windows
        ])
        print(f"{variant:7s}: {len(windows)} windows summarized in {time.time() - start:.1f}s")

    # Consistency: the zscore variant must reproduce the original pipeline exactly
    if os.path.exists(SUMMARY_PATH):
        original = torch.load(SUMMARY_PATH, weights_only=False)
        assert original["end_dates"] == dates, "Dates differ from topo_summary.pt."
        assert np.allclose(original["features"].numpy(), feats["zscore"], atol=1e-5), \
            "zscore variant does not match topo_summary.pt"
        print("Check passed: the zscore variant reproduces data/topo_summary.pt exactly.")

    for variant in ("global", "raw"):
        torch.save({
            "features": torch.from_numpy(feats[variant]),
            "end_dates": dates,
            "tickers": list(df_returns.columns),
            "feature_names": SUMMARY_FEATURE_NAMES,
            "config": {"window_size": 30, "step_size": 1, "kind": f"summary_{variant}"},
        }, VARIANT_PATHS[variant])
        print(f"Saved {VARIANT_PATHS[variant]}")

    # How much does each variant simply track volatility? Correlation of each feature with the
    # window's basket volatility (descriptive only: uses all windows, nothing is fitted).
    basket_vol = np.array([np.std(np.expm1(w).mean(axis=1)) for w in windows])
    rows = {v: [np.corrcoef(feats[v][:, j], basket_vol)[0, 1] if feats[v][:, j].std() > 0 else np.nan
                for j in range(len(SUMMARY_FEATURE_NAMES))] for v in VARIANT_PATHS}
    table = pd.DataFrame(rows, index=SUMMARY_FEATURE_NAMES)
    print("\n=== Correlation of each topology feature with the window's basket volatility ===")
    print(table.round(2).to_string())
    print("  Near 0 = the feature ignores volatility; near +/-1 = it mostly re-measures volatility.")


if __name__ == "__main__":
    main()
