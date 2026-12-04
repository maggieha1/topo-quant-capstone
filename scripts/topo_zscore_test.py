"""
Why did topology not help? Testing the Z-scoring hypothesis.

Hypothesis: per-stock Z-scoring removes the volatility level from each point cloud, so the
topology cannot see the information that best predicts forward volatility.

Same walk-forward folds, embargo gaps, train-only thresholds and logistic regressions as
topo_value_test.py, run for three topology variants (build_topo_variants.py):

  zscore   original: each stock scaled to std 1 within the window
  global   whole window divided by one number: keeps relative volatility, removes the level
  raw      no scaling: keeps the volatility level

For each variant:  topo_only  and  vol_topo (volatility + topology),  compared with  vol_only.

How to read it:
  raw topo_only >> zscore topo_only     -> Z-scoring removed useful information (hypothesis supported)
  raw vol_topo  >  vol_only (interval > 0) -> topology adds value once the level is kept
  raw vol_topo  ~  vol_only               -> restored topology only re-measures volatility

Run from the project folder (under a minute):
  python scripts/build_topo_variants.py     # once
  python scripts/topo_zscore_test.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from windowing import DATA_PATH, PROJECT_ROOT
from build_graph import TOPO_PATH
from dataloaders import embargo_gap
from dataset import MarketGraphDataset
from evaluation import trailing_vol_features
from walk_forward import check_fold_leakage, walk_forward_folds
from topo_value_test import N_BOOT, block_bootstrap_indices, fit_predict
from build_topo_variants import VARIANT_PATHS

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
WINDOW_SIZE, SEQ_LEN, HORIZON = 30, 5, 5
TEST_YEARS = [2023, 2024, 2025]


def topo_features(base, idx):
    end = np.array([base.end_window(s) for s in idx])
    return base.topo_features[end].numpy().astype(np.float64)


def bootstrap_diff(test_preds, challenger, reference, rng):
    """Mean-over-folds PR-AUC difference, resampled with 10-day blocks (labels overlap)."""
    diffs = []
    for _ in range(N_BOOT):
        per_fold = []
        for tp in test_preds:
            b = block_bootstrap_indices(len(tp["y"]), rng)
            yb = tp["y"][b]
            if 0 < yb.sum() < len(yb):
                per_fold.append(average_precision_score(yb, tp[challenger][b]) -
                                average_precision_score(yb, tp[reference][b]))
        if per_fold:
            diffs.append(np.mean(per_fold))
    return np.array(diffs)


def main():
    missing = [p for v, p in VARIANT_PATHS.items() if not os.path.exists(p)]
    if missing:
        sys.exit(f"Missing {missing}. Run: python scripts/build_topo_variants.py")
    warnings.filterwarnings("ignore", category=UserWarning)

    gap = embargo_gap(WINDOW_SIZE, SEQ_LEN, HORIZON)
    probe = MarketGraphDataset(csv_path=DATA_PATH, topo_path=TOPO_PATH, window_size=WINDOW_SIZE,
                               seq_len=SEQ_LEN, horizon=HORIZON)
    rows_index = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).index
    folds = walk_forward_folds(probe.sample_dates, TEST_YEARS, gap)

    results, test_preds = [], []
    for fold in folds:
        check_fold_leakage(fold, rows_index, WINDOW_SIZE, SEQ_LEN, HORIZON)
        thr = float(np.quantile(probe.sample_forward_vols[fold.train_idx], 0.85))  # train-only, as before
        bases = {v: MarketGraphDataset(csv_path=DATA_PATH, topo_path=p, window_size=WINDOW_SIZE, seq_len=SEQ_LEN,
                                       horizon=HORIZON, vol_threshold=thr) for v, p in VARIANT_PATHS.items()}
        ref = bases["zscore"]
        y_tr = ref.sample_labels[fold.train_idx].numpy().astype(int)
        y_te = ref.sample_labels[fold.test_idx].numpy().astype(int)
        vol_tr = np.log(trailing_vol_features(ref, fold.train_idx) + 1e-12)
        vol_te = np.log(trailing_vol_features(ref, fold.test_idx) + 1e-12)

        sets = {"vol_only": (vol_tr, vol_te)}
        for v, base in bases.items():
            t_tr, t_te = topo_features(base, fold.train_idx), topo_features(base, fold.test_idx)
            sets[f"topo_only_{v}"] = (t_tr, t_te)
            sets[f"vol_topo_{v}"] = (np.hstack([vol_tr, t_tr]), np.hstack([vol_te, t_te]))

        preds = {"y": y_te}
        both = 0 < y_te.sum() < len(y_te)
        for name, (X_tr, X_te) in sets.items():
            p, _ = fit_predict(X_tr, y_tr, X_te)
            preds[name] = p
            results.append({"fold": fold.name, "model": name, "n_stress": int(y_te.sum()), "base_rate": y_te.mean(),
                            "pr_auc": average_precision_score(y_te, p) if both else np.nan,
                            "roc_auc": roc_auc_score(y_te, p) if both else np.nan})
        test_preds.append(preds)

    res = pd.DataFrame(results)
    pd.set_option("display.width", 170)
    order = ["vol_only"] + [f"topo_only_{v}" for v in VARIANT_PATHS] + [f"vol_topo_{v}" for v in VARIANT_PATHS]

    print("=== Test PR-AUC by fold (logistic regression, train-only thresholds) ===")
    table = res.pivot(index="fold", columns="model", values="pr_auc")[order]
    table.insert(0, "base_rate", res.groupby("fold")["base_rate"].first().round(3))
    print(table.round(3).to_string())

    print("\n=== Mean over folds ===")
    means = res.groupby("model")[["pr_auc", "roc_auc"]].mean().loc[order]
    print(means.round(3).to_string())

    rng = np.random.default_rng(0)
    print("\n=== Block bootstrap (2,000 resamples, 10-day blocks): difference in mean test PR-AUC ===")
    verdicts = []
    for challenger, reference in [(f"topo_only_{v}", "topo_only_zscore") for v in ("global", "raw")] + \
                                 [(f"vol_topo_{v}", "vol_only") for v in VARIANT_PATHS]:
        d = bootstrap_diff(test_preds, challenger, reference, rng)
        observed = means.loc[challenger, "pr_auc"] - means.loc[reference, "pr_auc"]
        lo, hi = np.percentile(d, [5, 95])
        verdict = "better" if lo > 0 else ("worse" if hi < 0 else "no detectable difference")
        verdicts.append((challenger, reference, observed, verdict))
        print(f"  {challenger:18s} minus {reference:17s}: {observed:+.3f}  90% interval [{lo:+.3f}, {hi:+.3f}]  "
              f"-> {verdict} ({(d > 0).mean():.0%} of resamples > 0)")

    v = {f"{c}|{r}": verdict for c, r, _, verdict in verdicts}
    print("\n=== Reading ===")
    raw_vs_z = v["topo_only_raw|topo_only_zscore"]
    raw_add = v["vol_topo_raw|vol_only"]
    print(f"  Does removing Z-scoring make topology a better predictor on its own?  raw vs zscore: {raw_vs_z}")
    print(f"  Does topology add anything beyond volatility once the level is kept?  vol+raw vs vol: {raw_add}")
    if raw_vs_z == "better" and raw_add != "better":
        print("  -> Z-scoring did remove useful information, but restoring it only lets topology re-measure"
              " volatility: the shape itself adds nothing beyond volatility.")
    elif raw_add == "better":
        print("  -> Keeping the volatility level gives topology real extra value: Z-scoring was the problem.")
    else:
        print("  -> Removing Z-scoring does not detectably change topology's usefulness: Z-scoring is not the"
              " main reason topology failed.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    res.to_csv(os.path.join(RESULTS_DIR, "topo_zscore_test.csv"), index=False)
    print("\nSaved: results/topo_zscore_test.csv")


if __name__ == "__main__":
    main()
