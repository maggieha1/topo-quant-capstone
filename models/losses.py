"""
Composite loss for imbalanced regime-shift forecasting:

    L = FocalLoss(logits, targets; alpha, gamma) + l1_lambda * ||W_topo||_1

Focal Loss down-weights easy, confidently-correct examples so the rare stress
cases get more of the learning signal. The L1 term pushes the topology encoder's
weights toward zero, discouraging it from memorizing noise.
"""
import os
import sys
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")


class TopologicalRegimeLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, l1_lambda: float = 1e-5):
        """
        alpha:     weight on stress (y=1) examples; 1 - alpha on calm ones.
        gamma:     focusing strength. 0 = plain (alpha-weighted) BCE; 2 = standard focal loss.
        l1_lambda: strength of the L1 penalty on the topology encoder's Linear weights.
                   Default 1e-5: with 1e-4 the penalty is ~60% of the total loss at the start
                   of training and drowns out the prediction signal.
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.l1_lambda = l1_lambda
        self.last_components: Dict[str, float] = {}

    def focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Numerically stable BCE from raw logits (no log(0))
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)  # probability the model assigns to the TRUE class

        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_weight = alpha_t * (1.0 - p_t).pow(self.gamma)
        return (focal_weight * bce).mean()

    def topo_l1_penalty(self, model: nn.Module) -> torch.Tensor:
        """Sum of |weights| of the topology encoder's Linear layers (biases are not penalized)."""
        l1_norm = torch.zeros((), device=next(model.parameters()).device)
        for module in model.topo_encoder.modules():
            if isinstance(module, nn.Linear):
                l1_norm = l1_norm + module.weight.abs().sum()
        return l1_norm

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, model: nn.Module) -> torch.Tensor:
        focal = self.focal_loss(logits, targets)
        l1 = self.l1_lambda * self.topo_l1_penalty(model)
        self.last_components = {"focal": focal.item(), "l1": l1.item()}  # for logging
        return focal + l1


if __name__ == "__main__":
    sys.path.insert(0, SCRIPTS_DIR)
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "models"))
    from windowing import DATA_PATH
    from build_graph import TOPO_PATH
    from dataloaders import create_chronological_loaders
    from tgnn import TopologicalGNN

    torch.manual_seed(42)
    train_loader, _, _ = create_chronological_loaders(
        csv_path=DATA_PATH, topo_path=TOPO_PATH, batch_size=32, seq_len=5,
    )
    graph_seq, y = next(iter(train_loader))

    model = TopologicalGNN()
    criterion = TopologicalRegimeLoss(alpha=0.75, gamma=2.0, l1_lambda=1e-5)

    logits = model(graph_seq)
    loss = criterion(logits, y, model)
    loss.backward()

    # 1) Basic sanity: a finite scalar, and gradients reach both branches
    assert loss.ndim == 0, f"Loss must be scalar, got shape {tuple(loss.shape)}"
    assert torch.isfinite(loss), "Non-finite loss detected."
    for name, part in [("topo_encoder", model.topo_encoder), ("gat1", model.gat1), ("temporal_encoder", model.temporal_encoder)]:
        for pname, p in part.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"No/invalid gradient in {name}.{pname}"

    # 2) With gamma = 0 and alpha = 0.5, focal loss is exactly 0.5 x plain BCE
    plain = TopologicalRegimeLoss(alpha=0.5, gamma=0.0)
    test_logits = torch.tensor([2.0, -1.0, 0.3, -3.0])
    test_targets = torch.tensor([1.0, 0.0, 1.0, 1.0])
    bce_ref = F.binary_cross_entropy_with_logits(test_logits, test_targets)
    assert torch.isclose(plain.focal_loss(test_logits, test_targets), 0.5 * bce_ref), "gamma=0 check failed."

    # 3) Easy (confident, correct) examples are strongly down-weighted
    easy_logits, easy_targets = torch.tensor([5.0, -5.0]), torch.tensor([1.0, 0.0])
    easy_focal = criterion.focal_loss(easy_logits, easy_targets)
    easy_bce = F.binary_cross_entropy_with_logits(easy_logits, easy_targets)
    assert easy_focal < easy_bce * 0.05, "Focal loss failed to down-weight easy examples."

    # 4) Hard (confident, WRONG) examples keep most of their weight
    hard_logits, hard_targets = torch.tensor([-3.0]), torch.tensor([1.0])
    hard_ratio = criterion.focal_loss(hard_logits, hard_targets) / (
        criterion.alpha * F.binary_cross_entropy_with_logits(hard_logits, hard_targets))
    assert hard_ratio > 0.9, f"Hard example lost too much weight ({hard_ratio:.2f})."

    # 5) alpha: a stress example counts 3x a calm example at the same confidence (0.75 vs 0.25)
    pos = criterion.focal_loss(torch.tensor([-1.0]), torch.tensor([1.0]))
    neg = criterion.focal_loss(torch.tensor([1.0]), torch.tensor([0.0]))
    assert torch.isclose(pos / neg, torch.tensor(3.0)), "alpha weighting check failed."

    c = criterion.last_components
    l1_share = c["l1"] / (c["focal"] + c["l1"])
    print("Success! TopologicalRegimeLoss verified.")
    print(f"  Batch composite loss: {loss.item():.5f}  = focal {c['focal']:.5f} + L1 {c['l1']:.5f} "
          f"(L1 is {l1_share:.0%} of the total)")
    print(f"  Plain BCE on the same batch, for comparison: {F.binary_cross_entropy_with_logits(logits.detach(), y).item():.5f}")
    print(f"  Easy examples: BCE {easy_bce.item():.6f} -> Focal {easy_focal.item():.8f} "
          f"({easy_bce.item() / easy_focal.item():,.0f}x smaller)")
    print(f"  Hard example keeps {hard_ratio.item():.0%} of its (alpha-weighted) BCE")
    for lam in (1e-4, 1e-5, 1e-6):
        share = lam * criterion.topo_l1_penalty(model).item()
        print(f"  l1_lambda {lam:.0e}: L1 term would be {share / (c['focal'] + share):.0%} of the total")
    if l1_share > 0.5:
        print("  WARNING: the L1 term dominates the loss; lower l1_lambda.")
