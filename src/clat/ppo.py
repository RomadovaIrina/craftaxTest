"""PPO where one complete generated response is ONE composite action for one Craftax step.

    logp[t]  = sum_j log pi(y_t[j] | x_t, y_t[:j])   over all sampled response ids
               (reasoning, tags, action, EOS if sampled); prompt and padding excluded
    ratio[t] = exp(logp_new[t] - logp_old[t])
    L = -mean(min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)) + c_v*L_value - c_ent*L_ent + lambda_ratio*L_ratio

The value head reads the hidden state at the last PROMPT position (separator), before any
response token. GAE runs over environment steps; true termination does not bootstrap,
time-limit truncation bootstraps from V(final observation); recursion never crosses episodes.
Reward = native Craftax reward + one-time ``goal_bonus`` when the assigned goal is unlocked."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .generate import prompt_ids
from .runner import run_policy_episodes


# --------------------------------------------------------------------------- likelihoods

def pad_batch(seqs: list[list[int]], pad_id: int):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    attn = torch.zeros(len(seqs), T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        attn[i, :len(s)] = True
    return ids, attn


def _device(policy):
    return next(policy.parameters()).device


def sequence_logprobs(policy, pad_id: int, prompts: list[list[int]], responses: list[list[int]],
                      temperature: float = 1.0, detach_value: bool = False) -> dict:
    """Teacher-force the exact stored response ids under the same prompt. Returns summed
    response log-probs [B], per-token log-probs, values [B] (pre-response), model aux.
    Routing/chunk boundaries are recomputed by the current model inside this forward."""
    dev = _device(policy)
    seqs = [p + r for p, r in zip(prompts, responses)]
    ids, attn = pad_batch(seqs, pad_id)
    ids, attn = ids.to(dev), attn.to(dev)
    out = policy(ids, attn)
    logp_all = torch.log_softmax(out["logits"][:, :-1].float() / temperature, dim=-1)
    tok_lp = logp_all.gather(-1, ids[:, 1:, None]).squeeze(-1)
    mask = torch.zeros_like(tok_lp, dtype=torch.bool)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        mask[i, len(p) - 1:len(p) - 1 + len(r)] = True
    seq_lp = (tok_lp * mask).sum(-1)
    last_prompt = torch.tensor([len(p) - 1 for p in prompts], device=dev)
    h = out["hidden"][torch.arange(len(prompts), device=dev), last_prompt]
    values = policy.value_head((h.detach() if detach_value else h).float()).squeeze(-1)
    return {"logp": seq_lp, "token_logp": tok_lp, "mask": mask, "values": values, "aux": out["aux"], "attn": attn,
            "feat": h.detach()}


@torch.no_grad()
def sequence_logprobs_chunked(policy, pad_id, prompts, responses, temperature=1.0, batch: int = 16,
                              with_features: bool = False):
    """Log-probs and values of every sample; with ``with_features`` also the critic's input (the hidden
    state at the last prompt token), so the critic can be fitted without another pass through the LM."""
    lp, v, f = [], [], []
    for i in range(0, len(prompts), batch):
        o = sequence_logprobs(policy, pad_id, prompts[i:i + batch], responses[i:i + batch], temperature)
        lp.append(o["logp"].cpu())
        v.append(o["values"].cpu())
        if with_features:
            f.append(o["feat"].float().cpu())
    return (torch.cat(lp), torch.cat(v), torch.cat(f)) if with_features else (torch.cat(lp), torch.cat(v))


@torch.no_grad()
def prompt_values(policy, tok, prompts: list[str], batch: int = 32) -> list[float]:
    dev, out = _device(policy), []
    for i in range(0, len(prompts), batch):
        P = [prompt_ids(tok, p) for p in prompts[i:i + batch]]
        ids, attn = pad_batch(P, tok.pad_id)
        o = policy(ids.to(dev), attn.to(dev))
        last = torch.tensor([len(p) - 1 for p in P], device=dev)
        h = o["hidden"][torch.arange(len(P), device=dev), last]
        out += policy.value_head(h.float()).squeeze(-1).tolist()
    return out


def prompt_value(policy, tok, prompt: str) -> float:
    return prompt_values(policy, tok, [prompt])[0]


# --------------------------------------------------------------------------- advantages

def gae(rewards, values, next_values, terminated, episode_end, gamma: float, lam: float):
    """All inputs are 1-D over consecutive environment steps (episodes concatenated).
    next_values[t] = V(s_{t+1}); used only when the step did not truly terminate.
    episode_end[t] = terminated or truncated: stops the recursion at episode boundaries."""
    r = torch.as_tensor(rewards, dtype=torch.float64)
    v = torch.as_tensor(values, dtype=torch.float64)
    nv = torch.as_tensor(next_values, dtype=torch.float64)
    term = torch.as_tensor(terminated, dtype=torch.float64)
    end = torch.as_tensor(episode_end, dtype=torch.float64)
    adv = torch.zeros_like(r)
    nxt = 0.0
    for t in range(len(r) - 1, -1, -1):
        delta = r[t] + gamma * (1 - term[t]) * nv[t] - v[t]
        nxt = delta + gamma * lam * (1 - end[t]) * nxt
        adv[t] = nxt
    return adv, adv + v


def explained_variance(values, returns) -> float | None:
    """1 - Var(returns - values) / Var(returns): 1 = perfect critic, 0 = no better than a constant,
    negative = worse than a constant. None when it is undefined (fewer than 2 samples, constant returns)."""
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    r = torch.as_tensor(returns, dtype=torch.float64).reshape(-1)
    if r.numel() < 2 or float(r.var(unbiased=False)) < 1e-12:
        return None
    return float(1.0 - (r - v).var(unbiased=False) / r.var(unbiased=False))


def discounted_returns(ro, gamma: float) -> torch.Tensor:
    """Discounted return to go per step; bootstraps only where an episode ended on the time limit."""
    N = len(ro.rewards)
    mc = torch.zeros(N)
    run = 0.0
    for t in range(N - 1, -1, -1):
        if ro.episode_end[t]:
            run = 0.0 if ro.terminated[t] else ro.next_values[t]
        run = ro.rewards[t] + gamma * run
        mc[t] = run
    return mc


def pick_best(best, best_iteration, score, iteration):
    """Development-set checkpoint selection. ``score`` = (goal SR, return). The starting policy
    (iteration 0) is a candidate like any other and a later iteration must be strictly better to
    replace the current best. Returns (best score, its iteration, whether to save best.pt now)."""
    if best is None or tuple(score) > tuple(best):
        return list(score), iteration, True
    return list(best), best_iteration, False


def actor_phase(iteration: int, ev_before, warm: dict | None, ready: bool) -> str:
    """Critic warm-up rule. ``warm`` = {min_iters, max_iters, min_ev}; None = no frozen phase.
    ``ev_before`` is the critic's explained variance on this iteration's rollout BEFORE it is fitted on
    it (held out). Returns "frozen" (critic only), "train" (policy update), or "fail" (max_iters frozen
    iterations did not bring the critic to min_ev). Once released (``ready``) the actor stays released."""
    if not warm or ready:
        return "train"
    if iteration < warm["min_iters"]:
        return "frozen"
    if warm.get("min_ev") is None or (ev_before is not None and ev_before >= warm["min_ev"]):
        return "train"
    return "frozen" if iteration < warm["max_iters"] else "fail"


def adapt_lr(lr: float, kl_end, stopped: bool, target_kl: float, rule: dict | None) -> float:
    """Policy learning rate for the next update, from this update's measured KL. ``rule`` =
    {factor, min, max}; None = fixed rate. Cut short by the KL limit, or over it at the end: divide by
    factor (smaller steps, so the whole rollout is used). Ended below half the limit: multiply."""
    if not rule:
        return lr
    if stopped or (kl_end is not None and kl_end > target_kl):
        lr = lr / rule["factor"]
    elif kl_end is None or kl_end < target_kl / 2:
        lr = lr * rule["factor"]
    return min(rule["max"], max(rule["min"], lr))


def fit_value_head(head, opt, feats: torch.Tensor, targets: torch.Tensor, epochs: int, minibatch: int,
                   generator: torch.Generator) -> int:
    """Regress the critic head on fixed features. Only the head receives a gradient, so the language
    model cannot move (AdamW skips parameters without one). Returns the number of optimizer steps."""
    N, steps = len(targets), 0
    for _ in range(epochs):
        perm = torch.randperm(N, generator=generator)
        for i in range(0, N, minibatch):
            idx = perm[i:i + minibatch].to(feats.device)
            loss = 0.5 * (head(feats[idx].float()).squeeze(-1) - targets[idx]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
    opt.zero_grad(set_to_none=True)
    return steps


def normalize(adv: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if adv.numel() < 2:
        return adv - adv.mean() if adv.numel() else adv
    return (adv - adv.mean()) / (adv.std() + eps)


# --------------------------------------------------------------------------- rollouts

@dataclass
class Rollout:
    prompts: list = field(default_factory=list)  # prompt id lists
    responses: list = field(default_factory=list)  # response id lists
    logp_old: list = field(default_factory=list)
    values: list = field(default_factory=list)
    next_values: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    rewards_env: list = field(default_factory=list)
    terminated: list = field(default_factory=list)
    episode_end: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    parse_status: list = field(default_factory=list)
    actions: list = field(default_factory=list)  # executed action ids (NOOP for an invalid response)
    episodes: list = field(default_factory=list)
    policy_version: int = 0
    gen_cfg: dict = field(default_factory=dict)


@torch.no_grad()
def collect_rollouts(policy, tok, rows: list[dict], protocol: dict, gen_cfg: dict, goal_bonus: float = 1.0,
                     policy_version: int = 0, seed: int = 0, batch_envs: int = 32) -> Rollout:
    """Complete on-policy episodes (sampling). Invalid responses execute NOOP but remain policy
    samples with their own log-probabilities and rewards; nothing is discarded."""
    policy.eval()
    eps = run_policy_episodes(policy, tok, rows, protocol, gen_cfg, batch_envs=batch_envs, greedy=False,
                              seed_offset=seed, goal_bonus=goal_bonus, keep_ids=True)
    # V(final observation) is needed only for truncated episodes (time-limit bootstrap)
    trunc = [e for e in eps if e["truncated"]]
    last_v = dict(zip((e["episode_id"] for e in trunc),
                      prompt_values(policy, tok, [e["final_prompt"] for e in trunc]) if trunc else []))
    ro = Rollout(policy_version=policy_version, gen_cfg=dict(gen_cfg))
    for e in eps:
        st = e["steps"]
        vals = [s["value"] for s in st]
        ro.prompts += [s["prompt_ids"] for s in st]
        ro.responses += [s["response_ids"] for s in st]
        ro.logp_old += [s["logp"] for s in st]
        ro.values += vals
        ro.next_values += vals[1:] + [last_v.get(e["episode_id"], 0.0)]
        ro.rewards += [s["reward"] for s in st]
        ro.rewards_env += [s["reward_env"] for s in st]
        ro.terminated += [s["terminated"] for s in st]
        ro.episode_end += [s["terminated"] or s["truncated"] for s in st]
        ro.texts += [s["text"] for s in st]
        ro.parse_status += [s["parse_status"] for s in st]
        ro.actions += [s["action"] for s in st]
        ro.episodes.append({k: v for k, v in e.items() if k not in ("steps", "final_prompt")}
                           | {"steps": e["n_steps"], "invalid": e["n_invalid"],
                              "response_tokens": sum(s["response_tokens"] for s in st),
                              "response_bytes": sum(s["response_bytes"] for s in st)})
    return ro


def rollout_metrics(ro: Rollout) -> dict:
    """What a training curve is drawn from, for one rollout: the per-goal episode numbers
    (``metrics.episode_metrics``: success, return, length, deaths) and three measures of how spread
    out the policy is. ``entropy_per_token`` is the mean negative log-probability the policy gave
    its own sampled response tokens, an unbiased estimate of its average per-token entropy (nats);
    ``entropy_per_response`` is the same per whole response; ``action_entropy`` is the entropy of
    the executed actions pooled over the rollout (how varied the behaviour is, not a policy entropy)."""
    from .env import ACTION_NAMES
    from .metrics import episode_metrics

    m = episode_metrics(ro.episodes)
    out = {**m["all"], "by_goal": m["by_goal"]}
    n, n_tok = len(ro.logp_old), sum(len(r) for r in ro.responses)
    out["entropy_per_token"] = -sum(ro.logp_old) / max(1, n_tok)
    out["entropy_per_response"] = -sum(ro.logp_old) / max(1, n)
    out["response_tokens_mean"] = n_tok / max(1, n)
    counts: dict[int, int] = {}
    for a in ro.actions:
        counts[a] = counts.get(a, 0) + 1
    tot = max(1, len(ro.actions))
    ent = -sum(c / tot * math.log(c / tot) for c in counts.values())
    out["action_entropy"] = ent if ent > 0 else 0.0
    out["action_share"] = {ACTION_NAMES[a]: c / tot for a, c in sorted(counts.items(), key=lambda kv: -kv[1])}
    return out


# --------------------------------------------------------------------------- update

def ppo_update(policy, opt, tok, ro: Rollout, cfg: dict, current_version: int, log=print, actor_gate=None) -> dict:
    """cfg: gamma, gae_lambda, clip, vf_coef, ent_coef (must be 0: no sequence-entropy estimator
    implemented), epochs, minibatch, grad_clip, lambda_ratio, ratio_N, identity_tol,
    target_kl (optional: stop the remaining epochs once the mean approximate KL of the last
    ``kl_window`` minibatches exceeds it, never before a full window; without kl_window the window is
    max(4, accum) minibatches as in the first runs; applied identically in every compared run), value_pre_epochs / value_minibatch (critic passes over
    this rollout before the policy update), advantages ("after_fit": from the critic just fitted on this
    rollout, the first runs; "before_fit": from the critic as it was when the rollout was collected).

    ``actor_gate(ev_before_fit) -> bool``: called once with the critic's held-out explained variance on
    this rollout; False makes this a frozen-actor iteration (critic fit only, no policy update)."""
    if ro.policy_version != current_version:
        raise ValueError(f"rollout from policy v{ro.policy_version} cannot update v{current_version}")
    update_rule = cfg.get("update_rule", "clat")
    if update_rule not in {"clat", "cleanrl_minibatch", "verl_grpo"}:
        raise ValueError(f"Unknown PPO update rule: {update_rule}")
    is_grpo = update_rule == "verl_grpo"
    adv_mode = cfg.get("advantages", "after_fit")
    if adv_mode not in ("before_fit", "after_fit"):
        raise ValueError(f"advantages must be 'before_fit' or 'after_fit', not {adv_mode!r}")
    if cfg.get("ent_coef", 0.0) != 0.0:
        raise NotImplementedError("sequence-level entropy bonus is not defined in this implementation")
    dev = _device(policy)
    if is_grpo:
        from .grpo import grpo_policy_loss, outcome_advantages
        if cfg.get("value_pre_epochs") or cfg.get("vf_coef") or cfg.get("lambda_ratio"):
            raise ValueError("GRPO uses neither critic fitting nor auxiliary losses")
        adv, weights, group_stats = outcome_advantages(
            ro.episodes, cfg["group_size"], score_mode=cfg.get("grpo_score", "return_total"))
        if len(adv) != len(ro.rewards):
            raise ValueError("GRPO episode lengths do not match decisions")
        adv, weights = adv.to(dev), weights.to(dev)
    else:
        adv, ret = gae(ro.rewards, ro.values, ro.next_values, ro.terminated, ro.episode_end,
                       cfg["gamma"], cfg["gae_lambda"])
        adv_n = normalize(adv.float()).to(dev)
        ret = ret.float().to(dev)
    logp_old = torch.tensor(ro.logp_old, dtype=torch.float32)
    v_old = torch.tensor(ro.values, dtype=torch.float32)
    N = len(ro.rewards)
    temp = ro.gen_cfg.get("temperature", 1.0)

    # identity check: recomputed log-probs and values match the rollout before any update
    policy.eval()
    lp_chk, v_chk, feats = sequence_logprobs_chunked(policy, tok.pad_id, ro.prompts, ro.responses, temp,
                                                     batch=cfg["minibatch"], with_features=True)
    identity = {"max_abs_logp_diff": float((lp_chk - logp_old).abs().max()),
                "mean_abs_logp_diff": float((lp_chk - logp_old).abs().mean()),
                "max_abs_value_diff": float((v_chk - v_old).abs().max()),
                "max_ratio_minus_1": float((lp_chk - logp_old).exp().sub(1).abs().max()),
                "tolerance": cfg["identity_tol"], "n": N}
    diff = (lp_chk - logp_old).abs()
    identity["n_outliers"] = int((diff > cfg["identity_tol"]).sum())
    identity["outlier_frac"] = identity["n_outliers"] / max(1, N)
    log({"identity_check": identity})
    # The rollout scores each token from a forward over the prefix, the update from one forward over the
    # whole response. For a model with hard chunk boundaries a rare boundary can fall on the other side of
    # 0.5 between the two, which moves one sample by a lot while the mean stays tiny. A systematic
    # difference (mean, or many samples) is an error; a few isolated samples are counted and reported.
    if (not math.isfinite(identity["max_abs_logp_diff"]) or identity["mean_abs_logp_diff"] > cfg["identity_tol"] / 5
            or identity["outlier_frac"] > cfg.get("identity_max_outlier_frac", 0.0)):
        raise RuntimeError(f"rollout/update likelihood mismatch: {identity}")
    if cfg.get("recompute_logp_old", False):
        # ratio baseline = old policy scored by the SAME computation the update uses (exactly 1 at the start)
        logp_old, v_old = lp_chk.clone(), v_chk.clone()
    logp_old = logp_old.to(dev)
    detach_v = bool(cfg.get("detach_value", False))
    # critic quality on this rollout: before_fit is the critic the previous iterations left, scored on
    # data it has never seen; after_fit is the same data after the warm-up below (in-sample)
    if is_grpo:
        value_ev = {"before_fit": None, "after_fit": None}
        update_actor = bool(adv.ne(0).any())
    else:
        mc_all = discounted_returns(ro, cfg["gamma"])
        value_ev = {"before_fit": explained_variance(v_chk, mc_all), "after_fit": None}
        update_actor = True if actor_gate is None else bool(actor_gate(value_ev["before_fit"]))

    # critic passes over this rollout. Its input is detached from the language model, so the features
    # computed above stay exact while only the head trains: no further pass through the LM is needed.
    if cfg.get("value_pre_epochs", 0) > 0:
        if not detach_v:
            raise ValueError("value_pre_epochs needs detach_value=true (otherwise it would also train the policy)")
        gv = torch.Generator().manual_seed(cfg.get("seed", 0) + 7919 * (current_version + 1))
        feats = feats.to(dev)
        fit_value_head(policy.value_head, opt, feats, mc_all.to(dev), cfg["value_pre_epochs"],
                       cfg.get("value_minibatch", cfg["minibatch"]), gv)
        with torch.no_grad():
            v_new = policy.value_head(feats).squeeze(-1).float().cpu()
        value_ev["after_fit"] = explained_variance(v_new, mc_all)
        if adv_mode == "after_fit":
            vals = v_new.tolist()
            nxt = [ro.next_values[t] if ro.episode_end[t] else vals[t + 1] for t in range(N)]
            adv, ret = gae(ro.rewards, vals, nxt, ro.terminated, ro.episode_end, cfg["gamma"], cfg["gae_lambda"])
            adv_n = normalize(adv.float()).to(dev)
            ret = ret.float().to(dev)
    if not update_actor:  # frozen-actor iteration: the critic was fitted, the policy is exactly as before
        return {"identity": identity, "minibatches": [], "kl_stop": None, "adv_mean": float(adv.mean()),
                "adv_std": float(adv.float().std()) if N > 1 else 0.0, "return_mean": group_stats["outcome_mean"] if is_grpo else float(ret.mean()), "n_steps": N, "n_optimizer_steps": 0,
                **({"group_stats": group_stats} if is_grpo else {}),
                "n_excluded_outliers": 0, "value_ev": value_ev, "actor_updated": False, "kl_end": None}
    keep = (diff <= cfg["identity_tol"]) if not cfg.get("recompute_logp_old", False) else torch.ones(N, dtype=torch.bool)
    pool = torch.nonzero(keep).squeeze(-1)
    accum = int(cfg.get("accum", 1))

    stats, stopped = [], None
    g = torch.Generator().manual_seed(cfg.get("seed", 0) + current_version)
    kl_run, n_acc, actor_steps = [], 0, 0
    kl_win = int(cfg.get("kl_window") or max(4, accum))
    kl_need = kl_win if cfg.get("kl_window") else accum + 1  # samples required before the limit may stop an update
    opt.zero_grad(set_to_none=True)
    for epoch in range(cfg["epochs"]):
        perm = pool[torch.randperm(len(pool), generator=g)]
        for i in range(0, len(perm), cfg["minibatch"]):
            idx = perm[i:i + cfg["minibatch"]].tolist()
            out = sequence_logprobs(policy, tok.pad_id, [ro.prompts[j] for j in idx],
                                    [ro.responses[j] for j in idx], temp, detach_value=detach_v)
            if is_grpo:
                pg = grpo_policy_loss(out["logp"], logp_old[idx], adv[idx], weights[idx], cfg["clip"])
                log_ratio = (out["logp"] - logp_old[idx]).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                vl = pg.new_zeros(())
            elif update_rule == "cleanrl_minibatch":
                from .cleanrl_ppo import minibatch_losses

                pg, vl, log_ratio, ratio = minibatch_losses(
                    out["logp"], logp_old[idx], adv[idx].to(device=dev, dtype=torch.float32),
                    out["values"], v_old[idx].to(dev), ret[idx], cfg["clip"],
                )
            else:
                log_ratio = (out["logp"] - logp_old[idx]).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                a = adv_n[idx]
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * a).mean()
                vl = 0.5 * (out["values"] - ret[idx]).pow(2).mean()
            loss = pg + cfg["vf_coef"] * vl
            rl = None
            if cfg.get("lambda_ratio", 0.0) > 0:
                from .losses import ratio_loss_from_aux
                rl = ratio_loss_from_aux(out["aux"], out["attn"], cfg["ratio_N"])
                loss = loss + cfg["lambda_ratio"] * rl
            with torch.no_grad():
                if update_rule in {"cleanrl_minibatch", "verl_grpo"}:
                    kl = float(((ratio - 1) - log_ratio).mean())
                else:
                    kl = float((-log_ratio).mean())
                rec = {"epoch": epoch, "pg_loss": float(pg), "v_loss": float(vl),
                       "ratio_loss": None if rl is None else float(rl), "approx_kl": kl,
                       "clip_frac": float(((ratio - 1).abs() > cfg["clip"]).float().mean()),
                       "max_abs_log_ratio": float(log_ratio.abs().max()),
                       "finite": bool(math.isfinite(float(loss)))}
                if "n_chunks" in out["aux"]:
                    rec["bytes_per_chunk"] = float(out["aux"]["n_valid"].sum() / out["aux"]["n_chunks"].sum())
            if not rec["finite"]:
                raise FloatingPointError(f"non-finite PPO loss (reported, not clipped): {rec}")
            kl_run = (kl_run + [kl])[-kl_win:]  # early stop on a running mean, not one noisy minibatch
            if cfg.get("target_kl") is not None and len(stats) + 1 >= kl_need and sum(kl_run) / len(kl_run) > cfg["target_kl"]:
                stopped = {"epoch": epoch, "minibatch": i // cfg["minibatch"], "approx_kl": sum(kl_run) / len(kl_run)}
                break
            (loss / accum).backward()
            n_acc += 1
            if n_acc % accum == 0:
                rec["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"]))
                opt.step()
                actor_steps += 1
                opt.zero_grad(set_to_none=True)
            stats.append(rec)
        if stopped:
            break
    if n_acc % accum != 0 and not stopped:  # apply the last, partly filled accumulation group
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
        opt.step()
        actor_steps += 1
    opt.zero_grad(set_to_none=True)
    return {"identity": identity, "minibatches": stats, "kl_stop": stopped, "adv_mean": float(adv.mean()),
            "adv_std": float(adv.float().std()) if N > 1 else 0.0, "return_mean": group_stats["outcome_mean"] if is_grpo else float(ret.mean()), "n_steps": N, "n_optimizer_steps": actor_steps,
            **({"group_stats": group_stats} if is_grpo else {}),
            "n_excluded_outliers": int(N - len(pool)), "value_ev": value_ev, "actor_updated": actor_steps > 0 if is_grpo else True,
            "kl_end": sum(kl_run) / len(kl_run) if kl_run else None}
