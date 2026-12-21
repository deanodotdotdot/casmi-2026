"""Symmetric InfoNCE over a batch of spectrum and structure vectors (docs/rankers/class2_ranker.md, question 4).

For B spectrum vectors S and their B structure vectors T (both L2-normalised), the logits are the cosine
similarities divided by the temperature; the loss is the cross-entropy of the diagonal in both directions
(spectrum -> structure and structure -> spectrum), averaged. With hard negatives, the M negative structures N are
appended as extra columns of the spectrum-to-structure logits, shared across the batch: logits [S T^T | S N^T] of
shape (B, B + M); the positive index stays the diagonal and the structure-to-spectrum direction is unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def info_nce(spec: torch.Tensor, struct: torch.Tensor, temperature: float | torch.Tensor, negatives: torch.Tensor | None = None) -> torch.Tensor:
    """The loss for a batch; `negatives` is (M, d) or None."""
    b = spec.shape[0]
    target = torch.arange(b, device=spec.device)
    logits = spec @ struct.T
    if negatives is not None and negatives.shape[0] > 0:
        s2t = torch.cat([logits, spec @ negatives.T], dim=1) / temperature
    else:
        s2t = logits / temperature
    t2s = logits.T / temperature
    return 0.5 * (F.cross_entropy(s2t, target) + F.cross_entropy(t2s, target))


class Temperature(nn.Module):
    """The InfoNCE temperature: fixed, or learned through its logarithm when `learn` is set (kept above `minimum`)."""

    def __init__(self, value: float = 0.05, learn: bool = False, minimum: float = 0.01):
        super().__init__()
        self.learn, self.minimum = learn, minimum
        self.log_t = nn.Parameter(torch.tensor(math.log(value)), requires_grad=learn)

    def forward(self) -> torch.Tensor:
        return self.log_t.exp().clamp(min=self.minimum) if self.learn else self.log_t.exp().detach()

    @property
    def value(self) -> float:
        return float(self().item())
