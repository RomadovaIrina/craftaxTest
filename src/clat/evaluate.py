"""Closed-loop evaluation of a student checkpoint and episode-level summaries.

The same function evaluates checkpoints before and after RL: same manifest, instructions,
observation interface, episode limit, termination rule and generation protocol."""
from __future__ import annotations

import statistics
import time

import torch

from .metrics import achievement_sr, episode_metrics, goal_sr
from .models import ActorCritic
from .models.gpt2 import value_head_from_state
from .runner import run_policy_episodes
from .sft import load_checkpoint, require_student_prompt


def load_policy(path, device="cpu"):
    """Load a pretraining or PPO checkpoint. Returns (model_or_policy, tokenizer, blob)."""
    model, tok, blob = load_checkpoint(path, "cpu")
    require_student_prompt(blob, path)
    if blob.get("value_head") is not None:
        pol = ActorCritic(model)
        pol.value_head = value_head_from_state(model.d_model, blob["value_head"])
        model = pol
    return model.to(device).eval(), tok, blob


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize_episodes(eps: list[dict]) -> dict:
    steps = [s for e in eps for s in e["steps"]]
    n = len(steps)
    status: dict[str, int] = {}
    for s in steps:
        status[s["parse_status"]] = status.get(s["parse_status"], 0) + 1
    out = {
        "n_episodes": len(eps), "n_steps": n,
        "achievement_sr": achievement_sr([e["achievements"] for e in eps]),
        "goal_sr": goal_sr(eps),
        "goal_sr_overall": sum(bool(e["goal_reached"]) for e in eps) / max(1, len(eps)),
        "return_env_mean": _mean([e["return_env"] for e in eps]),
        "return_env_sd": statistics.pstdev([e["return_env"] for e in eps]) if len(eps) > 1 else 0.0,
        "episode_len_mean": _mean([e["n_steps"] for e in eps]),
        "episode_len_median": statistics.median([e["n_steps"] for e in eps]) if eps else None,
        "valid_output_rate": status.get("ok", 0) / max(1, n),
        "fallback_rate": sum(s["fallback"] for s in steps) / max(1, n),
        "ineffective_valid_rate": sum((not s["fallback"]) and (not s["state_changed"]) for s in steps) / max(1, n),
        "parse_status": status,
        "stop_reasons": {r: sum(s["stop_reason"] == r for s in steps) for r in sorted({s["stop_reason"] for s in steps})},
        "tokens_in_mean": _mean([s["prompt_tokens"] for s in steps]),
        "tokens_out_mean": _mean([s["response_tokens"] for s in steps]),
        "bytes_in_mean": _mean([s["prompt_bytes"] for s in steps]),
        "bytes_out_mean": _mean([s["response_bytes"] for s in steps]),
        "decision_latency_s_mean": _mean([s["latency_s"] for s in steps]),
        "terminated_by": {k: sum(e["terminated_by"] == k for e in eps) for k in ("env", "goal")},
        "truncated": sum(e["truncated"] for e in eps),
    }
    cp = [s["chunks_prompt"] for s in steps if s.get("chunks_prompt") is not None]
    if cp:
        ct = [s["chunks_total"] for s in steps if s.get("chunks_total") is not None]
        out.update(chunks_prompt_mean=_mean(cp), chunks_total_mean=_mean(ct),
                   bytes_per_chunk_prompt=sum(s["prompt_bytes"] for s in steps) / max(1, sum(cp)))
    if eps and all(k in e for e in eps for k in ("return_total", "n_steps", "goal")):
        m = episode_metrics(eps)  # the usual RL numbers per goal: return is only comparable within a goal
        out.update(by_goal=m["by_goal"], died=m["all"]["died"], died_need_zero=m["all"]["died_need_zero"],
                   died_hostile_near=m["all"]["died_hostile_near"], step_limit=m["all"]["step_limit"],
                   episode_len_success_mean=m["all"]["len_success_mean"], episode_len_fail_mean=m["all"]["len_fail_mean"])
    if any("slot_status" in s for s in steps):  # action-point decoding: how often it applied and changed the action
        scored = [s for s in steps if s.get("slot_status") == "scored"]
        out.update(slot_status={k: sum(s.get("slot_status") == k for s in steps)
                                for k in sorted({s.get("slot_status") for s in steps} - {None})},
                   slot_scored_rate=len(scored) / max(1, n),
                   slot_override_rate=sum(bool(s["slot_override"]) for s in scored) / max(1, len(scored)))
    return out


def evaluate_policy(policy, tok, rows, protocol: dict, gen_cfg: dict, greedy: bool = False, batch_envs: int = 32,
                    seed_offset: int = 0, log=None, rule=None, keep_slot: bool = False):
    dev = next(policy.parameters()).device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    eps = run_policy_episodes(policy, tok, rows, protocol, gen_cfg, batch_envs=batch_envs, greedy=greedy,
                              seed_offset=seed_offset, log=log, rule=rule, keep_slot=keep_slot)
    summary = summarize_episodes(eps)
    if rule is not None:
        summary["slot"] = rule.describe()
    summary.update(wall_s=time.time() - t0, greedy=greedy, seed_offset=seed_offset, protocol=protocol,
                   gen_cfg=gen_cfg, batch_envs=batch_envs,
                   peak_vram_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None)
    return eps, summary
