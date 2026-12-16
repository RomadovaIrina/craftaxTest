"""Outcome GRPO for multi-step Craftax episodes with one composite action per response."""
from __future__ import annotations

import numpy as np
import torch

from .data import rl_schedule
from .verl_grpo import compute_grpo_outcome_advantage, compute_policy_loss


def grouped_schedule(iteration, batch, seed, size):
    if size < 2 or batch <= 0 or batch % size:
        raise ValueError("Require complete groups with at least two attempts")
    maps = rl_schedule(iteration, batch // size, seed)
    return [dict(row, episode_id=f"{row['episode_id']}-g{j}",
                 gen_seed=row["gen_seed"] + 100_003 * j)
            for row in maps for j in range(size)]


def outcome_advantages(episodes, size, score_mode="return_total"):
    """Broadcast one within-map advantage to every decision of that attempt.

    Equal weight per episode: the final reduction over shuffled decisions uses
    N_decisions / (N_episodes * episode_length) to match seq-mean-token-mean.
    """
    if score_mode not in ("return_total", "goal_only"):
        raise ValueError(f"Unknown GRPO score: {score_mode}")
    count = len(episodes)
    if size < 2 or not count or count % size:
        raise ValueError("Incomplete GRPO group")
    lengths = torch.tensor([e["n_steps"] for e in episodes], dtype=torch.long)
    if lengths.min() < 1:
        raise ValueError("Empty trajectory")
    groups, seen = [], set()
    for i in range(0, count, size):
        members = episodes[i:i + size]
        key = (members[0]["map_seed"], members[0]["env_seed"], members[0]["goal"])
        if key in seen or any((e["map_seed"], e["env_seed"], e["goal"]) != key for e in members):
            raise ValueError("Invalid group of map, environment and goal")
        seen.add(key)
        if len({e["gen_seed"] for e in members}) != size:
            raise ValueError("Duplicate sampling seed")
        # Ignore floating-point roundoff in Craftax's 0.1-point reward increments.
        returns = [round(float(e["return_total"]), 5) for e in members]
        successes = [int(e["goal_reached"]) for e in members]
        if not np.isfinite(returns).all() or any(x not in (0, 1) for x in successes):
            raise ValueError("Invalid GRPO episode outcome")
        # Native rewards and goal bonus stay in the logs even in the binary arm.
        scores = successes if score_mode == "goal_only" else returns
        groups.append(dict(map_seed=key[0], env_seed=key[1], goal=key[2],
                           gen_seeds=[e["gen_seed"] for e in members], scores=scores,
                           successes=sum(successes), goal_reached=successes, returns=returns))
    scores = torch.tensor([x for g in groups for x in g["scores"]], dtype=torch.float64)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite episode reward")
    adv, _ = compute_grpo_outcome_advantage(
        scores[:, None], torch.ones_like(scores[:, None]), np.arange(count) // size)
    tied = torch.tensor([len(set(g["scores"])) == 1 for g in groups])
    adv = adv.flatten().masked_fill(tied.repeat_interleave(size), 0).float()
    if not torch.isfinite(adv).all():
        raise ValueError("Non-finite group advantage")
    weights = lengths.sum() / (count * lengths.float())
    stats = dict(groups=groups, grpo_score=score_mode, tied_groups=int(tied.sum()),
                 signal_groups=len(groups) - int(tied.sum()),
                 signal_steps=int(lengths.view(-1, size)[~tied].sum()),
                 groups_with_mixed_success=sum(0 < g["successes"] < size for g in groups),
                 group_count=len(groups), outcome_mean=float(scores.mean()))
    return adv.repeat_interleave(lengths), weights.repeat_interleave(lengths), stats


def grpo_policy_loss(logp, old, adv, weights, clip):
    # A decision is one sampled LM response, exactly as in the paired PPO run.
    # Positive weights commute with clipping. Do not normalize again per minibatch.
    a = (adv * weights).to(logp)
    loss, _, _, _ = compute_policy_loss(
        old[:, None], logp[:, None], a[:, None], torch.ones_like(logp[:, None]),
        cliprange=clip, loss_agg_mode="token-mean")
    return loss
