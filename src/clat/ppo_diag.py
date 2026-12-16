"""Read a PPO training log: did the updates move the policy, was the critic usable, did the policy
improve on its own training rollouts. Training rollouts (100 episodes per iteration on rl_train maps)
are a far larger sample than the development evaluations, so they carry the before/after comparison
used for choosing settings. Nothing here touches the final maps."""
from __future__ import annotations

import math


def _iters(recs: list[dict]) -> list[dict]:
    its, prev = [], 0
    for r in recs:
        if r.get("rollout_goal_sr") is None:
            continue
        n = r.get("rollout_episodes")
        if n is None:  # logs of the first runs carry only the running total
            n = r["episodes"] - prev
        prev = r.get("episodes", prev + n)
        its.append({**r, "rollout_episodes": n, "actor_updated": r.get("actor_updated", True)})
    return its


def _pool(its: list[dict]) -> dict:
    n = sum(r["rollout_episodes"] for r in its)
    return {"iterations": [r["iteration"] for r in its], "episodes": n,
            "goal_sr": sum(r["rollout_goal_sr"] * r["rollout_episodes"] for r in its) / n,
            "return_env": sum(r["rollout_return_env"] * r["rollout_episodes"] for r in its) / n}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pool_goals(its: list[dict]) -> dict | None:
    """Per goal over several rollouts (logs written since per-goal numbers are recorded): episodes,
    success, environment return, length, deaths."""
    if not its or any(not r.get("rollout_by_goal") for r in its):
        return None
    out = {}
    for goal in its[0]["rollout_by_goal"]:
        cells = [r["rollout_by_goal"][goal] for r in its if goal in r["rollout_by_goal"]]
        n = sum(c["n"] for c in cells)
        w = lambda k: sum(c[k] * c["n"] for c in cells) / n  # noqa: E731
        out[goal] = {"n": n, "goal_sr": w("goal_sr"), "return_env": w("return_env_mean"), "len": w("len_mean"),
                     "died": sum(c["died"] for c in cells),
                     "died_need_zero": None if any(c["died_need_zero"] is None for c in cells)
                     else sum(c["died_need_zero"] for c in cells)}
    return out


def diagnose(recs: list[dict], window: int = 3) -> dict:
    """``first`` / ``last``: the first and last ``window`` iterations' rollouts pooled. A rollout is
    collected before its iteration's update, so every rollout up to and including the first unfrozen
    iteration comes from the starting policy."""
    its = _iters(recs)
    if len(its) < 2 * window:
        raise ValueError(f"need at least {2 * window} iterations, the log has {len(its)}")
    upd = [r for r in its if r["actor_updated"]]
    frozen = len(its) - len(upd)
    first, last = _pool(its[:window]), _pool(its[-window:])
    se = math.sqrt(first["goal_sr"] * (1 - first["goal_sr"]) / first["episodes"]
                   + last["goal_sr"] * (1 - last["goal_sr"]) / last["episodes"])
    released = upd[0] if upd else None
    return {"iterations": len(its), "frozen_iterations": frozen, "actor_updates": len(upd),
            "env_steps": its[-1]["env_steps"], "first": first, "last": last,
            "delta_goal_sr": last["goal_sr"] - first["goal_sr"], "delta_se": se,
            "first_window_is_start_policy": window <= frozen + 1,
            "approx_kl_mean": _mean([r.get("approx_kl") for r in upd]),
            "approx_kl_max": max((r["approx_kl"] for r in upd if r.get("approx_kl") is not None), default=None),
            "clip_frac_mean": _mean([r.get("clip_frac") for r in upd]),
            "kl_stops": sum(r.get("kl_stop") is not None for r in upd),
            "lr_first": upd[0].get("lr") if upd else None, "lr_last": upd[-1].get("lr_next", upd[-1].get("lr")) if upd else None,
            "critic_ev_at_release": released and released.get("value_ev_before_fit"),
            "critic_gate_at_release": released and released.get("critic_gate"),
            "critic_ev_held_out_last": _mean([r.get("value_ev_before_fit") for r in its[-window:]]),
            "identity_outliers_max": max((r.get("identity_outliers") or 0 for r in its), default=0),
            "by_goal": {"first": _pool_goals(its[:window]), "last": _pool_goals(its[-window:])},
            "entropy_per_token": [_mean([r.get("entropy_per_token") for r in its[:window]]),
                                  _mean([r.get("entropy_per_token") for r in its[-window:]])],
            "dev": [{"iteration": r["iteration"], **r["dev"]} for r in recs if r.get("dev")]}


def _f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def render(name: str, d: dict, recs: list[dict]) -> str:
    f, l = d["first"], d["last"]
    z = f"{d['delta_goal_sr'] / d['delta_se']:+.1f} standard errors" if d["delta_se"] > 0 else "no spread to compare against"
    out = [f"# PPO training log: {name}", "",
           f"{d['iterations']} iterations, {d['env_steps']:,} environment steps: {d['frozen_iterations']} with the actor "
           f"frozen (critic only), {d['actor_updates']} policy updates.", "",
           "## Did the policy improve on its own training rollouts", "",
           "| Rollouts | Iterations | Episodes | Goal success | Env return |", "|---|---|---|---|---|",
           f"| first | {f['iterations'][0]}-{f['iterations'][-1]} | {f['episodes']} | {_f(f['goal_sr'])} | {_f(f['return_env'])} |",
           f"| last | {l['iterations'][0]}-{l['iterations'][-1]} | {l['episodes']} | {_f(l['goal_sr'])} | {_f(l['return_env'])} |", "",
           f"Change in goal success: {d['delta_goal_sr']:+.3f}, standard error {d['delta_se']:.3f} ({z}). "
           + ("The first rows are all rollouts of the starting policy."
              if d["first_window_is_start_policy"] else "The first rows already include updated policies."), "",
           "Different maps in every iteration, sampled actions; these are training maps, not an evaluation.", "",
           "## Were the updates real", "",
           f"- KL per update: mean {_f(d['approx_kl_mean'], 4)}, max {_f(d['approx_kl_max'], 4)}; "
           f"stopped by the KL limit in {d['kl_stops']} of {d['actor_updates']} updates",
           f"- policy learning rate: {'-' if d['lr_first'] is None else format(d['lr_first'], '.1e')} at the first update, "
           f"{'-' if d['lr_last'] is None else format(d['lr_last'], '.1e')} after the last",
           f"- clipped samples: {_f(None if d['clip_frac_mean'] is None else 100 * d['clip_frac_mean'], 1)}%",
           f"- critic, held-out explained variance: {_f(d['critic_ev_at_release'])} when the actor was released "
           f"(gate: {d['critic_gate_at_release'] or 'none'}), {_f(d['critic_ev_held_out_last'])} over the last rollouts",
           f"- likelihood-check outliers, worst iteration: {d['identity_outliers_max']}", ""]
    if d["dev"]:
        out += ["## Development maps (sampled, small sample)", "", "| Iteration | Episodes | Goal success | Env return |",
                "|---|---|---|---|"]
        out += [f"| {r['iteration']} | {r.get('n', '-')} | {_f(r.get('goal_sr'))} | {_f(r.get('return_env'))} |" for r in d["dev"]]
        out += [""]
    bg = d.get("by_goal") or {}
    if bg.get("first") and bg.get("last"):
        out += ["## Per goal, first against last rollouts", "",
                "Environment return grows with the depth of the goal, so compare it only within a row.", "",
                "| Goal | Episodes | Goal success | Env return | Episode length | Died | of them with a need at 0 |",
                "|---|---|---|---|---|---|---|"]
        for goal, a in bg["first"].items():
            b = bg["last"].get(goal)
            if b is None:
                continue
            nz = lambda c: "-" if c["died_need_zero"] is None else str(c["died_need_zero"])  # noqa: E731
            out.append(f"| {goal} | {a['n']} -> {b['n']} | {_f(a['goal_sr'])} -> {_f(b['goal_sr'])} | "
                       f"{_f(a['return_env'])} -> {_f(b['return_env'])} | {_f(a['len'], 0)} -> {_f(b['len'], 0)} | "
                       f"{a['died']} -> {b['died']} | {nz(a)} -> {nz(b)} |")
        e0, e1 = d.get("entropy_per_token") or (None, None)
        out += ["", f"Policy entropy estimate per response token (nats): {_f(e0, 3)} -> {_f(e1, 3)}.", ""]
    out += ["## Every iteration", "",
            "| Iter | Phase | Steps | Goal success | Env return | LR | KL | Clipped % | KL stop | Critic EV held out | after fit |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in _iters(recs):
        out.append(f"| {r['iteration']} | {'update' if r['actor_updated'] else 'frozen'} | {r['env_steps']:,} | "
                   f"{_f(r['rollout_goal_sr'])} | {_f(r['rollout_return_env'])} | "
                   f"{format(r['lr'], '.1e') if r.get('lr') and r['actor_updated'] else '-'} | {_f(r.get('approx_kl'), 4)} | "
                   f"{_f(None if r.get('clip_frac') is None else 100 * r['clip_frac'], 1)} | "
                   f"{'yes' if r.get('kl_stop') else ''} | {_f(r.get('value_ev_before_fit'))} | {_f(r.get('value_ev_after_fit'))} |")
    return "\n".join(out) + "\n"
