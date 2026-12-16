"""CleanRL ppo.py minibatch losses, adapted for stored LM responses.

Upstream commit fe8d8a03c41a7ef5b523e2e354bd01c363e786bb.
Copyright (c) 2019 CleanRL developers. MIT. See CLEANRL_LICENSE.
"""
import torch


def minibatch_losses(new_logp, old_logp, advantages, values, old_values, returns, clip):
    """Apply the upstream normalized actor objective and clipped value objective."""
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    if advantages.numel() > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    pg_loss = torch.maximum(
        -advantages * ratio,
        -advantages * torch.clamp(ratio, 1 - clip, 1 + clip),
    ).mean()
    clipped_values = old_values + torch.clamp(values - old_values, -clip, clip)
    value_loss = 0.5 * torch.maximum(
        (values - returns).square(),
        (clipped_values - returns).square(),
    ).mean()
    return pg_loss, value_loss, log_ratio, ratio
