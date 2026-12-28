"""H-Optimus-1 multiscale Dual Pool MIL architecture.

The network and normalization functions are copied from the training script.
Default model settings correspond to hoptimus1_multiscale_optuna trial_0000.

Inputs to DualPoolMIL.forward: [N, 4608], float32, produced by concatenating
the independently L2-normalized 0.50, 1.00 and 2.00 MPP embeddings.
N includes all accepted patches from every slide of the patient.
Outputs: logits [8], attention [N, 4], orthogonality loss (scalar).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("COD", "COF", "FD", "HG-OS", "JTOF", "LG-OS", "Other", "PSOF")
SCALES = (0.50, 1.00, 2.00)
FEATURE_DIM_PER_SCALE = 1536
INPUT_DIM = FEATURE_DIM_PER_SCALE * len(SCALES)
ATTENTION_DIM = 128
ATTENTION_HEADS = 4
ADAPTER_HIDDEN = 768
DROPOUT = 0.45
DUAL_TOP_FRAC = 0.10


def l2_normalize(feats: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return feats / (feats.norm(dim=-1, keepdim=True) + eps)


class FeatureAdapter(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, pdrop: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(pdrop),
            nn.Linear(hidden, in_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class GatedAttentionScorer(nn.Module):
    """Gated attention scorer: tanh(Vx) * sigmoid(Ux) -> scalar score."""
    def __init__(self, in_dim: int, attn_dim: int, dropout: float):
        super().__init__()
        self.tanh = nn.Linear(in_dim, attn_dim)
        self.sigmoid = nn.Linear(in_dim, attn_dim)
        self.proj = nn.Linear(attn_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.tanh(x)) * torch.sigmoid(self.sigmoid(x))
        h = self.drop(h)
        return self.proj(h).squeeze(1)


def _resolve_topk(n: int, topk: int, topk_frac: float) -> int:
    if topk > 0 and topk_frac > 0:
        raise ValueError("Use either topk or topk_frac, not both.")
    if topk_frac > 0:
        return max(1, int(round(n * topk_frac)))
    return topk


def _attention_pool(x: torch.Tensor, scores: torch.Tensor, k: int = 0):
    """Return pooled feature and full attention vector [N,1]."""
    if k > 0 and k < x.size(0):
        vals, idx = torch.topk(scores, k)
        a = torch.softmax(vals, dim=0).unsqueeze(1)
        pooled = (a * x[idx]).sum(0)
        a_full = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
        a_full[idx] = a
    else:
        a_full = torch.softmax(scores, dim=0).unsqueeze(1)
        pooled = (a_full * x).sum(0)
    return pooled, a_full


class DualPoolMIL(nn.Module):
    """Attention pooling + complementary bag statistics.

    The final representation concatenates:
      * all gated-attention pooled heads
      * elementwise max across patches
      * mean of the most-attended patches
      * per-feature standard deviation

    This tests whether diagnosis depends on more than a single weighted mean.
    """
    def __init__(
        self,
        in_dim: int,
        attn_dim: int,
        num_classes: int,
        heads: int,
        dropout: float,
        topk: int,
        topk_frac: float,
        adapter: Optional[nn.Module],
        dual_top_frac: float = 0.10,
    ):
        super().__init__()
        if not (0.0 < dual_top_frac <= 1.0):
            raise ValueError("dual_top_frac must be in (0,1].")
        self.heads = heads
        self.topk = topk
        self.topk_frac = topk_frac
        self.dual_top_frac = dual_top_frac
        self.adapter = adapter
        self.scorers = nn.ModuleList([
            GatedAttentionScorer(in_dim, attn_dim, dropout) for _ in range(heads)
        ])
        # heads attention vectors + max + top-attention mean + std
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_dim * (heads + 3)),
            nn.Dropout(dropout),
            nn.Linear(in_dim * (heads + 3), num_classes),
        )

    def forward(self, x: torch.Tensor):
        if self.adapter is not None:
            x = self.adapter(x)

        pooled, attn_all = [], []
        raw_scores = []
        k = _resolve_topk(x.size(0), self.topk, self.topk_frac)
        for scorer in self.scorers:
            scores = scorer(x)
            pooled_h, a_full = _attention_pool(x, scores, k)
            pooled.append(pooled_h)
            attn_all.append(a_full)
            raw_scores.append(scores)

        # Rank patches by the mean score across attention heads. This statistic is
        # independent of whether attention pooling itself uses top-k.
        mean_score = torch.stack(raw_scores, dim=1).mean(dim=1)
        n_top = max(1, int(round(x.size(0) * self.dual_top_frac)))
        n_top = min(n_top, x.size(0))
        idx_top = torch.topk(mean_score, n_top).indices

        max_pool = x.max(dim=0).values
        top_mean = x[idx_top].mean(dim=0)
        # unbiased=False avoids NaN when a bag contains one patch.
        std_pool = x.std(dim=0, unbiased=False)

        combined = torch.cat(pooled + [max_pool, top_mean, std_pool], dim=0).unsqueeze(0)
        logits = self.classifier(combined).squeeze(0)
        A = torch.cat(attn_all, dim=1)

        ortho_loss = torch.tensor(0.0, device=x.device)
        if self.training and self.heads > 1:
            h_norm = F.normalize(torch.stack(pooled), dim=1)
            gram = h_norm @ h_norm.T
            ortho_loss = ((gram - torch.eye(self.heads, device=x.device)) ** 2).mean()
        return logits, A, ortho_loss


def build_model() -> DualPoolMIL:
    """Construct the architecture of the saved multiscale trial checkpoints."""
    return DualPoolMIL(
        in_dim=INPUT_DIM,
        attn_dim=ATTENTION_DIM,
        num_classes=len(CLASSES),
        heads=ATTENTION_HEADS,
        dropout=DROPOUT,
        topk=0,
        topk_frac=0.0,
        adapter=FeatureAdapter(INPUT_DIM, hidden=ADAPTER_HIDDEN),
        dual_top_frac=DUAL_TOP_FRAC,
    )


def load_model(checkpoint: str | Path, device: str | torch.device = "cpu") -> DualPoolMIL:
    """Load the original raw state_dict checkpoint and disable training behavior."""
    model = build_model()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate MIL checkpoints with a synthetic bag.")
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for checkpoint in args.checkpoints:
        model = load_model(checkpoint, args.device)
        with torch.inference_mode():
            for n in (1, 16):
                bag = torch.zeros(n, INPUT_DIM, device=args.device)
                logits, attention, _ = model(bag)
                if logits.shape != (len(CLASSES),) or attention.shape != (n, ATTENTION_HEADS):
                    raise RuntimeError(f"Unexpected output shape for {checkpoint}")
                if not torch.isfinite(logits).all() or not torch.isfinite(attention).all():
                    raise RuntimeError(f"Non-finite output for {checkpoint}")
        print(f"OK: {checkpoint}")
