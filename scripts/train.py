"""
Training loop with overfitting safeguards:
  - AdamW with weight decay (penalizes large weights)
  - early stopping on VALIDATION loss, restoring the best epoch's weights
  - per-epoch train vs. validation loss and PR-AUC, so the generalization gap is visible
  - gradient clipping for stability
"""
import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


@torch.no_grad()
def predict(model: nn.Module, loader) -> Tuple[np.ndarray, np.ndarray]:
    """Stress probabilities and true labels for every sample in the loader (eval mode, no dropout)."""
    model.eval()
    probs, ys = [], []
    for graph_seq, y in loader:
        probs.append(torch.sigmoid(model(graph_seq)))
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


@torch.no_grad()
def mean_loss(model: nn.Module, loader, loss_fn) -> float:
    model.eval()
    total, n = 0.0, 0
    for graph_seq, y in loader:
        total += loss_fn(model(graph_seq), y).item() * len(y)
        n += len(y)
    return total / n


def safe_pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def make_losses(loss: str, pos_weight: float, focal_alpha: float = 0.75,
                focal_gamma: float = 2.0, l1_lambda: float = 1e-5):
    """
    Returns (train_loss(logits, y, model), eval_loss(logits, y)).
      "bce":   class-weighted BCE (pos_weight = negatives / positives in TRAIN)
      "focal": focal loss + L1 on the topology encoder (models/losses.py). The eval loss is the
               focal part only, so early stopping tracks prediction quality, not weight size.
    """
    if loss == "bce":
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        return (lambda logits, y, model: bce(logits, y)), bce
    if loss == "focal":
        from losses import TopologicalRegimeLoss  # models/ must be on sys.path
        crit = TopologicalRegimeLoss(alpha=focal_alpha, gamma=focal_gamma, l1_lambda=l1_lambda)
        return crit, crit.focal_loss
    raise ValueError(f"Unknown loss '{loss}' (use 'bce' or 'focal').")


def train_model(model: nn.Module, train_loader, val_loader, pos_weight: float,
                max_epochs: int = 60, lr: float = 1e-3, weight_decay: float = 1e-2,
                patience: int = 10, grad_clip: float = 1.0, log_every: int = 5,
                verbose: bool = True, loss: str = "bce", focal_alpha: float = 0.75,
                focal_gamma: float = 2.0, l1_lambda: float = 1e-5) -> Tuple[List[Dict[str, float]], int]:
    """
    Trains with the chosen loss ("bce" or "focal") and early stopping on validation loss.
    Returns the per-epoch history and the best epoch; the model ends with the best epoch's weights.
    """
    train_loss_fn, loss_fn = make_losses(loss, pos_weight, focal_alpha, focal_gamma, l1_lambda)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: List[Dict[str, float]] = []
    best_val, best_epoch, best_state, bad_epochs = float("inf"), 0, None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for graph_seq, y in train_loader:
            optimizer.zero_grad()
            loss = train_loss_fn(model(graph_seq), y, model)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        # Evaluate train and val the same way (eval mode) so the gap is a fair comparison
        train_loss = mean_loss(model, train_loader, loss_fn)
        val_loss = mean_loss(model, val_loader, loss_fn)
        p_tr, y_tr = predict(model, train_loader)
        p_va, y_va = predict(model, val_loader)
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                  "train_pr_auc": safe_pr_auc(y_tr, p_tr), "val_pr_auc": safe_pr_auc(y_va, p_va)}
        history.append(record)

        improved = val_loss < best_val - 1e-4
        if improved:
            best_val, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1

        if verbose and (epoch == 1 or epoch % log_every == 0 or improved and epoch < 3):
            print(f"    epoch {epoch:3d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
                  f"train PR-AUC {record['train_pr_auc']:.3f} | val PR-AUC {record['val_pr_auc']:.3f}")

        if bad_epochs >= patience:
            if verbose:
                print(f"    early stop at epoch {epoch} (no val improvement for {patience} epochs)")
            break

    model.load_state_dict(best_state)
    return history, best_epoch


def overfitting_summary(history: List[Dict[str, float]], best_epoch: int) -> Dict[str, float]:
    """Generalization gap at the chosen epoch, and how much val loss worsened after it."""
    best = history[best_epoch - 1]
    last = history[-1]
    return {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_loss": best["train_loss"],
        "val_loss": best["val_loss"],
        "loss_gap": best["val_loss"] - best["train_loss"],
        "train_pr_auc": best["train_pr_auc"],
        "val_pr_auc": best["val_pr_auc"],
        "val_loss_rise_after_best": last["val_loss"] - best["val_loss"],
    }


# ---------------------------------------------------------------------------
# Single training run with device support and best-model checkpointing (Day 21)
# ---------------------------------------------------------------------------
import os
import sys


def compute_pr_auc(y_true, y_scores) -> float:
    """
    Average precision (PR-AUC) without scikit-learn.
    Returns NaN (not 0.0) when there are no stress samples: PR-AUC is undefined then,
    and 0.0 would wrongly look like a terrible model.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    ys = y_true[np.argsort(-y_scores, kind="mergesort")]
    precision = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return float((precision * ys).sum() / ys.sum())


def set_seed(seed: int = 42) -> None:
    """Seeds every random source so a training run can be repeated exactly."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_curves(history: Dict[str, list], out_dir: str, random_pr_auc: float = None,
                         best_epoch: int = None) -> Tuple[str, str]:
    """
    Saves the per-epoch history to JSON and a 3-panel PNG: loss, validation PR-AUC, learning rate.
    One measure per panel (no dual axes); lines are direct-labelled so colour is never the only cue.
    """
    import json
    import matplotlib
    matplotlib.use("Agg")  # never opens a window, so it cannot hang a terminal
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401  (used for the learning-rate axis)

    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "train_history.json")
    png_path = os.path.join(out_dir, "training_curves.png")
    with open(json_path, "w") as f:
        json.dump(history, f, indent=2)

    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("Epoch", color=ink2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.tick_params(colors=ink2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)

    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color=blue, linewidth=2, label="Train")
    ax.plot(epochs, history["val_loss"], color=orange, linewidth=2, linestyle="--", label="Validation")
    for key, label, color in (("train_loss", "Train", blue), ("val_loss", "Validation", orange)):
        ax.annotate(label, (epochs[-1], history[key][-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=ink)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink)
    style(ax, "Loss")

    ax = axes[1]
    ax.plot(epochs, history["val_pr_auc"], color=blue, linewidth=2, marker="o", markersize=4)
    if random_pr_auc is not None:
        ax.axhline(random_pr_auc, color=ink2, linewidth=1, linestyle=":")
        ax.annotate(f"random guessing ({random_pr_auc:.3f})", (epochs[0], random_pr_auc), xytext=(0, 4),
                    textcoords="offset points", fontsize=9, color=ink2)
    if best_epoch:
        best = history["val_pr_auc"][best_epoch - 1]
        ax.plot([best_epoch], [best], marker="o", markersize=9, color=blue, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"best: epoch {best_epoch}, {best:.3f}", (best_epoch, best), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=9, color=ink)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))  # headroom so the label never touches the title
    style(ax, "Validation PR-AUC")

    ax = axes[2]
    ax.step(epochs, history["lr"], where="post", color=blue, linewidth=2)
    ax.set_yscale("log")
    levels = sorted(set(history["lr"]))
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(levels))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1e}"))
    if len(levels) == 1:
        ax.set_ylim(levels[0] / 2, levels[0] * 2)
    style(ax, "Learning rate (log scale)")

    fig.tight_layout()
    fig.savefig(png_path, dpi=150, facecolor="white")
    plt.close(fig)
    return json_path, png_path


def to_device(graph_seq, device):
    """graph_seq is a Python list of L PyG Batch objects, so each one is moved separately."""
    return [g.to(device) for g in graph_seq]


def train_one_epoch(model, loader, train_loss_fn, optimizer, device, max_grad_norm: float = 1.0) -> float:
    model.train()
    total, n = 0.0, 0
    for graph_seq, y in loader:
        graph_seq, y = to_device(graph_seq, device), y.to(device)
        optimizer.zero_grad()
        loss = train_loss_fn(model(graph_seq), y, model)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)  # GRU + attention can spike
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, eval_loss_fn, device):
    """Returns (mean loss, PR-AUC, probabilities, labels) in eval mode."""
    model.eval()
    total, n, probs, ys = 0.0, 0, [], []
    for graph_seq, y in loader:
        graph_seq, y = to_device(graph_seq, device), y.to(device)
        logits = model(graph_seq)
        total += eval_loss_fn(logits, y).item() * len(y)
        n += len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.cpu().numpy())
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    return total / max(n, 1), compute_pr_auc(ys, probs), probs, ys


def load_checkpoint(path: str, device: str = "cpu"):
    """Rebuilds the trained model and its train-fitted scaler from a checkpoint file."""
    from normalization import FeatureScaler
    from tgnn import TopologicalGNN

    payload = torch.load(path, map_location=device, weights_only=False)  # our own file
    model = TopologicalGNN(**payload["model_config"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    scaler = FeatureScaler(**payload["scaler"])
    return model, scaler, payload


def run_training(topo: str = "summary", loss: str = "focal", epochs: int = 30, es_patience: int = 8,
                 lr_patience: int = 3, lr: float = 1e-3, weight_decay: float = 1e-2, batch_size: int = 32,
                 seed: int = 42, l1_lambda: float = 1e-5, ckpt_path: str = None) -> str:
    """
    Trains one TopologicalGNN on the chronological TRAIN block, keeps the epoch with the best
    VALIDATION PR-AUC, and saves it (with its scaler, threshold and config) to models/best_tgnn.pt.
      - ReduceLROnPlateau halves the learning rate when val PR-AUC stalls for `lr_patience` epochs
      - early stopping after `es_patience` epochs without improvement (es_patience > lr_patience)
      - per-epoch history saved to results/train_history.json and results/training_curves.png
    The test block is not touched.
    """
    if es_patience <= lr_patience:
        raise ValueError("es_patience must be larger than lr_patience, so the learning rate can drop first.")
    from windowing import DATA_PATH, PROJECT_ROOT
    from build_graph import TOPO_PATH
    from build_topo_summary import SUMMARY_PATH
    from dataloaders import chronological_split_indices, embargo_gap
    from dataset import MarketGraphDataset
    from walk_forward import Fold, build_fold, check_fold_leakage

    sys.path.insert(0, os.path.join(PROJECT_ROOT, "models"))
    from tgnn import TopologicalGNN, count_params

    import pandas as pd

    window_size, seq_len, horizon = 30, 5, 5
    topo_path = {"summary": SUMMARY_PATH, "landscape": TOPO_PATH}[topo]
    if not os.path.exists(topo_path):
        raise FileNotFoundError(f"{topo_path} not found. Build it first.")
    ckpt_path = ckpt_path or os.path.join(PROJECT_ROOT, "models", "best_tgnn.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # Chronological split with the 39-window embargo; standardization and threshold from TRAIN only
    probe = MarketGraphDataset(csv_path=DATA_PATH, topo_path=TOPO_PATH, window_size=window_size,
                               seq_len=seq_len, horizon=horizon)
    tr, va, te = chronological_split_indices(len(probe), embargo_gap(window_size, seq_len, horizon))
    fold = Fold("chronological", tr, va, te)
    check_fold_leakage(fold, pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).index,
                       window_size, seq_len, horizon)
    fd = build_fold(DATA_PATH, topo_path, fold, window_size=window_size, seq_len=seq_len,
                    horizon=horizon, batch_size=batch_size, seed=seed, probe=probe)
    d = fd.base.sample_dates
    train_rate = float(fd.base.sample_labels[tr].mean())
    val_stress = int(fd.base.sample_labels[va].sum())
    print(f"TRAIN {len(tr)} samples ({d[tr[0]]} to {d[tr[-1]]}, {train_rate:.1%} stress) | "
          f"VAL {len(va)} samples ({d[va[0]]} to {d[va[-1]]}, {val_stress} stress)")

    set_seed(seed)
    model_config = dict(topo_in_dim=fd.base.topo_features.shape[1])
    model = TopologicalGNN(**model_config).to(device)
    train_loss_fn, eval_loss_fn = make_losses(loss, (1 - train_rate) / train_rate, l1_lambda=l1_lambda)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=lr_patience, min_lr=1e-5)
    print(f"Model: {count_params(model):,} parameters | topo = {topo} | loss = {loss} | seed = {seed}")

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_pr_auc": [], "lr": []}
    best_pr_auc, best_epoch, bad_epochs = -1.0, 0, 0
    train_losses = history["train_loss"]
    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]  # the rate used during this epoch
        train_loss = train_one_epoch(model, fd.train_loader, train_loss_fn, optimizer, device)
        val_loss, val_pr_auc, _, _ = evaluate(model, fd.val_loader, eval_loss_fn, device)
        assert np.isfinite(train_loss) and np.isfinite(val_loss), f"Non-finite loss at epoch {epoch}."
        for key, value in (("epoch", epoch), ("train_loss", train_loss), ("val_loss", val_loss),
                           ("val_pr_auc", val_pr_auc), ("lr", current_lr)):
            history[key].append(float(value))

        if np.isfinite(val_pr_auc):
            scheduler.step(val_pr_auc)  # halves the LR after `lr_patience` epochs without a new best

        saved = ""
        if np.isfinite(val_pr_auc) and val_pr_auc > best_pr_auc + 1e-4:
            best_pr_auc, best_epoch, bad_epochs = val_pr_auc, epoch, 0
            torch.save({
                "state_dict": model.state_dict(),
                "model_config": model_config,
                "scaler": fd.scaler.state_dict(),
                "vol_threshold": fd.vol_threshold,
                "topo": topo, "loss": loss, "seed": seed, "epoch": epoch,
                "val_pr_auc": val_pr_auc,
                "train_dates": (d[tr[0]], d[tr[-1]]), "val_dates": (d[va[0]], d[va[-1]]),
            }, ckpt_path)
            saved = " [saved]"
        else:
            bad_epochs += 1

        print(f"Epoch {epoch:02d}/{epochs:02d} | LR: {current_lr:.1e} | Train Loss: {train_loss:.5f} | "
              f"Val Loss: {val_loss:.5f} | Val PR-AUC: {val_pr_auc:.4f}{saved}")
        if bad_epochs >= es_patience:
            print(f"Early stopping at epoch {epoch}: no validation PR-AUC improvement for {es_patience} epochs "
                  f"(best {best_pr_auc:.4f} at epoch {best_epoch}).")
            break

    # Verify the checkpoint: reload it and reproduce its validation PR-AUC exactly
    assert os.path.exists(ckpt_path), "Checkpoint was not saved."
    reloaded, _, payload = load_checkpoint(ckpt_path, device=str(device))
    _, reloaded_pr_auc, _, _ = evaluate(reloaded, fd.val_loader, eval_loss_fn, device)
    assert np.isclose(reloaded_pr_auc, payload["val_pr_auc"]), "Reloaded checkpoint does not reproduce its score."

    val_rate = val_stress / len(va)
    json_path, png_path = save_training_curves(history, os.path.join(PROJECT_ROOT, "results"),
                                               random_pr_auc=val_rate, best_epoch=best_epoch)
    drops = sum(1 for a, b in zip(history["lr"], history["lr"][1:]) if b < a)
    print(f"\nLearning rate: {history['lr'][0]:.1e} -> {history['lr'][-1]:.1e} ({drops} reduction(s))")
    print(f"Best epoch {best_epoch} | val PR-AUC {best_pr_auc:.4f} "
          f"(random guessing would score about {val_rate:.3f}) | reload check passed")
    print(f"Train loss: epoch 1 {train_losses[0]:.4f} -> last {train_losses[-1]:.4f} "
          f"({'down' if train_losses[-1] < train_losses[0] else 'NOT down'})")
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved training curves: {json_path} and {png_path}")
    print("Note: the test block (Jul-Dec 2025) was not used; it has no stress windows (see README).")
    return ckpt_path


if __name__ == "__main__":
    import argparse

    from windowing import PROJECT_ROOT
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "models"))

    parser = argparse.ArgumentParser(description="Train one TGNN and save the best checkpoint.")
    parser.add_argument("--topo", default="summary", choices=["summary", "landscape"])
    parser.add_argument("--loss", default="focal", choices=["focal", "bce"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--es-patience", type=int, default=8, help="early-stopping patience (epochs)")
    parser.add_argument("--lr-patience", type=int, default=3, help="epochs without improvement before halving LR")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="5-epoch smoke test")
    args = parser.parse_args()

    # Sanity check: the no-dependency PR-AUC matches scikit-learn
    rng = np.random.default_rng(0)
    y_chk, s_chk = (rng.random(500) < 0.15).astype(float), rng.random(500)
    assert np.isclose(compute_pr_auc(y_chk, s_chk), average_precision_score(y_chk, s_chk)), "PR-AUC mismatch."
    assert np.isnan(compute_pr_auc(np.zeros(5), np.arange(5))), "PR-AUC with no positives should be NaN."

    run_training(topo=args.topo, loss=args.loss, epochs=5 if args.quick else args.epochs,
                 es_patience=args.es_patience, lr_patience=args.lr_patience, seed=args.seed)
