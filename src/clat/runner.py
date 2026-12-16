"""Run a student policy in Craftax: many episodes in lockstep, one batched generation per tick.

Used identically for evaluation (before/after RL) and for PPO rollouts, so the observation
interface, episode limit, termination rule and invalid-output policy are shared by construction.
Each episode samples from its own generator (seeded by the manifest's ``gen_seed`` plus an
explicit offset), so results do not depend on batch composition."""
from __future__ import annotations

import time

import torch

from .env import GOALS, CraftaxAdapter, decode_observation, vitals
from .generate import generate_batch, generate_batch_slot
from .prompts import executed_action, parse_response, student_prompt


def run_policy_episodes(policy, tok, rows: list[dict], protocol: dict, gen_cfg: dict, batch_envs: int = 32,
                        greedy: bool = False, seed_offset: int = 0, goal_bonus: float = 1.0,
                        keep_ids: bool = False, log=None, rule=None, keep_slot: bool = False) -> list[dict]:
    """Returns one dict per episode (same order as ``rows``):
        meta fields + "steps": [{prompt_tokens, prompt_bytes, response_tokens, response_bytes,
        text, parse_status, action, fallback, reward_env, reward, value, logp, stop_reason,
        terminated, truncated, new_achievements, state_changed, chunks_prompt, chunks_total,
        latency_s (batch wall time / batch size), pos (row, column, floor after the step),
        vitals (health, food, drink, energy, hostile_near in the observation the response was written for),
        [prompt_ids, response_ids]}]
    plus "final_prompt" (student prompt of the last observation, for bootstrap values), "end_vitals" (vitals
    before the last action) and "death" (None unless the episode ended by death: whether a need was at 0
    and whether a hostile creature was within 2 cells, read from end_vitals: circumstances, not a verdict).

    With ``rule`` (``clat.rules``) the action is chosen at the action point (``generate_batch_slot``)
    and every step also records slot_status, slot_chosen, slot_model_top, slot_override (the chosen
    action is not the model's most likely one), slot_tau; with ``keep_slot`` also slot_l, slot_feat."""
    if rule is not None and greedy:
        raise ValueError("a rule chooses by sampling; greedy decoding cannot be combined with it")
    results: list[dict | None] = [None] * len(rows)
    queue = list(enumerate(rows))
    slots: list[dict] = []

    def start(idx, row):
        env = CraftaxAdapter(row["goal"], row["map_seed"], row["env_seed"], max_steps=protocol["max_steps"],
                             end_on_goal=protocol["end_on_goal"])
        g = torch.Generator().manual_seed(int(row["gen_seed"]) + int(seed_offset))
        return {"idx": idx, "row": row, "env": env, "gen": g, "steps": [], "t0": time.time(),
                "goal_text": GOALS[row["goal"]][0], "rule_state": rule.start(row, env) if rule is not None else None}

    while queue or slots:
        while queue and len(slots) < batch_envs:
            slots.append(start(*queue.pop(0)))
        views = [decode_observation(s["env"].obs) for s in slots]
        prompt_goals = [s["row"]["goal"] for s in slots]
        if rule is not None:
            prompt_goals = [rule.prompt_goal(s["rule_state"], view, goal)
                            for s, view, goal in zip(slots, views, prompt_goals)]
        prompts = [student_prompt(s["env"].obs, GOALS[goal][0]) for s, goal in zip(slots, prompt_goals)]
        t0 = time.time()
        if rule is None:
            gens = generate_batch(policy, tok, prompts, greedy=greedy,
                                  generators=None if greedy else [s["gen"] for s in slots], **gen_cfg)
        else:
            for s, view in zip(slots, views):
                rule.observe(s["rule_state"], view, s["env"].position())

            def decide(i, l, feat, slots=slots, views=views):
                return rule.decide(slots[i]["rule_state"], views[i], slots[i]["row"]["goal"], l, feat)

            gens = generate_batch_slot(policy, tok, prompts, decide, [s["gen"] for s in slots], keep_slot=keep_slot,
                                       **gen_cfg)
        dt = (time.time() - t0) / len(slots)
        keep = []
        for s, prompt, g, view, prompt_goal in zip(slots, prompts, gens, views, prompt_goals):
            parsed = parse_response(g.text)
            act, fb = executed_action(parsed)
            res = s["env"].step(act)
            step = {"prompt_tokens": len(g.prompt_ids), "prompt_bytes": len(prompt.encode("utf-8")),
                    "response_tokens": len(g.response_ids), "response_bytes": len(g.response_bytes),
                    "text": g.text, "parse_status": parsed.status, "action": act, "fallback": fb,
                    "reward_env": res.reward_env,
                    "reward": res.reward_env + (goal_bonus if res.goal_reached else 0.0),
                    "value": g.value, "logp": g.logp_sum, "stop_reason": g.stop_reason,
                    "terminated": res.terminated, "truncated": res.truncated,
                    "new_achievements": res.new_achievements, "state_changed": res.state_changed,
                    "chunks_prompt": g.n_chunks_prompt, "chunks_total": g.n_chunks_total, "latency_s": dt,
                    "pos": list(s["env"].position()), "vitals": vitals(view)}
            if g.slot is not None:
                sl = g.slot
                step.update(prompt_goal=prompt_goal, slot_status=sl["status"],
                            slot_chosen=sl["chosen"], slot_model_top=sl["model_top"],
                            slot_override=None if sl["chosen"] is None else sl["chosen"] != sl["model_top"],
                            slot_tau=sl["tau"])
                if keep_slot:
                    step.update(slot_l=sl["l"], slot_feat=sl["feat"])
            if keep_ids:
                step["prompt_ids"], step["response_ids"] = g.prompt_ids, g.response_ids
            s["steps"].append(step)
            if s["env"].done:
                env, row = s["env"], s["row"]
                results[s["idx"]] = {
                    **{k: row[k] for k in ("episode_id", "goal", "map_seed", "env_seed", "gen_seed")},
                    "n_steps": len(s["steps"]), "return_env": sum(x["reward_env"] for x in s["steps"]),
                    "return_total": sum(x["reward"] for x in s["steps"]),
                    "achievements": env.unlocked_achievements(), "goal_reached": env.goal_reached,
                    "terminated": res.terminated, "truncated": res.truncated, "terminated_by": res.terminated_by,
                    "n_invalid": sum(x["fallback"] for x in s["steps"]), "wall_s": time.time() - s["t0"],
                    "end_vitals": step["vitals"],
                    "death": None if env.goal_reached or res.terminated_by != "env" else {
                        "need_zero": min(step["vitals"][k] for k in ("food", "drink", "energy")) == 0,
                        "hostile_near": step["vitals"]["hostile_near"]},
                    "final_prompt": student_prompt(env.obs, s["goal_text"]), "steps": s["steps"]}
                if log:
                    r = results[s["idx"]]
                    log({k: r[k] for k in ("episode_id", "n_steps", "return_env", "goal_reached", "n_invalid")})
            else:
                keep.append(s)
        slots = keep
    return results
