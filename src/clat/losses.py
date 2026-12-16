"""H-Net ratio (load-balancing) loss, H-Net paper section 2.3.2, with padding masks.

Official ``hnet/utils/train.py::load_balancing_loss`` uses unmasked means over the whole
minibatch:  N/(N-1) * ((N-1)*F*G + (1-F)*(1-G)),
    F = mean(boundary_mask)   (discrete, no gradient)
    G = mean(boundary_prob)   (keeps autograd -> gradient reaches the router)
Here the means run over VALID positions only (prompt + response tokens, specials included,
the mandatory first boundary included), pooled over the current minibatch.
At F = G = 1/N the loss is 1, not 0."""
from __future__ import annotations

import torch


def ratio_loss(boundary_mask: torch.Tensor, boundary_prob: torch.Tensor, valid: torch.Tensor, N: float) -> torch.Tensor:
    if not N > 1:
        raise ValueError("target compression N must be > 1")
    valid = valid.bool()
    n = valid.sum().clamp_min(1)
    F_ = (boundary_mask.bool() & valid).sum().float() / n
    G = (boundary_prob.float() * valid).sum() / n
    return N / (N - 1) * ((N - 1) * F_ * G + (1 - F_) * (1 - G))


def ratio_loss_from_aux(aux: dict, valid: torch.Tensor, N: float) -> torch.Tensor:
    """``aux['router']`` is a list of (boundary_mask, boundary_prob) per hierarchy stage; the
    stage losses are summed. Models without a router (GPT-2) have no ratio term."""
    stages = aux.get("router", [])
    if not stages:
        raise ValueError("model exposes no router outputs; the ratio loss does not apply")
    return sum(ratio_loss(m, p, valid, N) for m, p in stages)
