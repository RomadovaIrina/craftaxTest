"""PPO fine-tuning of a pretrained student; one full response = one composite action (resumable).

    python scripts/train_ppo.py --config configs/ppo_r1_hybrid.json [--seed 0] [--set budget_env_steps=2000] [--smoke]

Each iteration: collect ``episodes_per_iter`` complete on-policy episodes with the current
policy (shared schedule across runs), verify that recomputed sequence log-probabilities match
the rollout, then update. Rollouts are never stored or reused across policy versions; a
resumed run restarts at the beginning of the interrupted iteration.

With ``critic_warmup`` = {min_iters, max_iters, min_ev, on_fail} the first iterations keep the actor
frozen and train only the critic. The actor is released at the first iteration >= min_iters whose
rollout the critic explains to at least ``min_ev`` BEFORE being fitted on it (held out). If max_iters
frozen iterations are not enough: on_fail "continue" releases it anyway and records the failed gate,
"stop" saves and exits with code 3. Frozen iterations count towards the interaction budget.

With ``lr_adapt`` = {factor, min, max} the policy learning rate of the next update follows this update's
measured KL (clat.ppo.adapt_lr); the critic's rate is fixed. Same rule in every compared run.

Writes ``runs/ppo/<name>_s<seed>/``: config.json, env.json, init.json (hashes of the starting
policy and value head, used to prove R1 and R3 start identically), log.jsonl, last.pt, best.pt."""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import balanced_order, load_json, rl_schedule  # noqa: E402
from clat.evaluate import evaluate_policy  # noqa: E402
from clat.models import ActorCritic  # noqa: E402
from clat.ppo import actor_phase, adapt_lr, collect_rollouts, pick_best, ppo_update, rollout_metrics  # noqa: E402
from clat.runs import JsonlLog, env_info, load_config, pick_device, state_hash, write_json  # noqa: E402
from clat.sft import load_checkpoint, param_groups, require_student_prompt, save_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--smoke", action="store_true", help="two tiny iterations; not a result")
ap.add_argument("--no-resume", action="store_true")
args = ap.parse_args()

cfg = load_config(args.config, args.set)
if args.seed is not None:
    cfg["seed"] = args.seed
if args.smoke:
    cfg.update(budget_env_steps=2 * cfg["episodes_per_iter"] * 4, dev_eval_every=1, dev_episodes=5)
    if cfg.get("critic_warmup"):  # one frozen iteration, then two updates
        cfg.update(budget_env_steps=3 * cfg["episodes_per_iter"] * 4,
                   critic_warmup={"min_iters": 1, "max_iters": 1, "min_ev": None, "on_fail": "continue"})
    cfg["protocol"]["max_steps"] = 4
    cfg["gen"]["max_response_bytes"] = 96
    cfg["name"] += "_SMOKE"
seed = cfg["seed"]
out = Path(cfg.get("out_root", "runs/ppo")) / f"{cfg['name']}_s{seed}"
dev = pick_device(cfg.get("device", "auto"))
ppo = cfg["ppo"]
is_grpo = ppo.get("update_rule") == "verl_grpo"
if is_grpo and (cfg.get("critic_warmup") or cfg.get("lr_adapt") or cfg.get("group_size", 1) < 2):
    raise ValueError("GRPO needs grouped episodes, no critic warm-up and a fixed LR")

model, tok, init_blob = load_checkpoint(cfg["init_ckpt"], "cpu")
prompt_version = require_student_prompt(init_blob, cfg["init_ckpt"])  # rollouts render this version
policy = ActorCritic(model, value_init_seed=cfg["value_init_seed"], value_hidden=cfg.get("value_hidden", 0)).to(dev)
if is_grpo:
    policy.value_head.requires_grad_(False)  # kept only for checkpoint and runner compatibility
warm = cfg.get("critic_warmup")
if ppo.get("lambda_ratio", 0) > 0 and init_blob["arch"] == "gpt2":
    sys.exit("lambda_ratio > 0 needs a router; GPT-2 has none")
for _p in policy.value_head.parameters():  # the fresh critic head learns at its own rate (same in every run)
    _p._optim = {"lr_multiplier": ppo.get("value_lr", ppo["lr"]) / ppo["lr"]}
opt = torch.optim.AdamW(param_groups(policy, ppo["lr"], ppo.get("weight_decay", 0.0)), betas=tuple(ppo["betas"]))
_head = {id(p) for p in policy.value_head.parameters()}
actor_groups = [g for g in opt.param_groups if not any(id(p) in _head for p in g["params"])]
state = {"lr": ppo["lr"], "iteration": 0, "env_steps": 0, "episodes": 0, "optimizer_steps": 0, "generated_tokens": 0,
         "generated_bytes": 0, "train_seconds": 0.0, "best_dev": None, "best_iteration": None,
         "actor_updates": 0, "frozen_iterations": 0, "critic_ready_iteration": None, "critic_gate_failed": False}
init = {"init_ckpt": cfg["init_ckpt"], "arch": init_blob["arch"], "policy_hash": state_hash(policy.lm.state_dict()),
        "value_head_hash": state_hash(policy.value_head.state_dict()), "value_init_seed": cfg["value_init_seed"],
        "trainable_params": sum(p.numel() for p in policy.parameters() if p.requires_grad),
        "frozen_params": sum(p.numel() for p in policy.parameters() if not p.requires_grad)}

out.mkdir(parents=True, exist_ok=True)
last = out / "last.pt"
if last.exists() and not args.no_resume:
    blob = torch.load(last, map_location="cpu", weights_only=False)
    if blob["cfg"] != cfg:
        sys.exit(f"{last} was written with a different config; refusing to resume")
    policy.lm.load_state_dict(blob["model"])
    policy.value_head.load_state_dict(blob["value_head"])
    opt.load_state_dict(blob["optimizer"])
    state = {**state, **blob["counters"]}
    torch.set_rng_state(blob["rng"]["torch"])
    print("resumed at iteration", state["iteration"])
else:
    for f in ("log.jsonl", "episodes.jsonl", "best.pt"):  # nothing of an earlier run may pass as this one's
        (out / f).unlink(missing_ok=True)
    write_json(out / "init.json", init)
write_json(out / "config.json", cfg)
write_json(out / "env.json", env_info())
log = JsonlLog(out / "log.jsonl")
# balanced: every goal equally represented (the manifest itself is ordered by goal)
dev_rows = balanced_order(load_json(cfg["dev_manifest"]))[: cfg["dev_episodes"]] if cfg.get("dev_eval_every") else []


def save(name):
    save_checkpoint(out / name, policy.lm, tok, init_blob["arch"], opt, None, state, cfg,
                    extra={"value_head": policy.value_head.state_dict(), "policy_version": state["iteration"],
                           "init": init, "student_prompt_version": prompt_version})


def dev_eval():
    _, s = evaluate_policy(policy, tok, dev_rows, cfg["protocol"], cfg["gen"], greedy=False,
                           batch_envs=cfg["batch_envs"], seed_offset=cfg.get("dev_seed_offset", 0))
    keep = ("n", "goal_sr", "return_env_mean", "return_env_sd", "len_mean", "len_success_mean", "len_fail_mean", "died",
            "died_need_zero", "died_hostile_near", "step_limit")
    return {"goal_sr": s["goal_sr_overall"], "return_env": s["return_env_mean"], "return_env_sd": s["return_env_sd"],
            "valid": s["valid_output_rate"], "len": s["episode_len_mean"], "n": s["n_episodes"], "died": s["died"],
            "died_need_zero": s["died_need_zero"], "step_limit": s["step_limit"],
            "by_goal": {g: {k: c[k] for k in keep} for g, c in s["by_goal"].items()}}


if state["iteration"] == 0 and dev_rows and not (out / "log.jsonl").exists():
    d0 = dev_eval()  # the starting policy is the first candidate for best.pt
    state["best_dev"], state["best_iteration"], _ = pick_best(None, None, (d0["goal_sr"], d0["return_env"]), 0)
    save("best.pt")
    log({"iteration": 0, "env_steps": 0, "dev": d0})

while state["env_steps"] < cfg["budget_env_steps"]:
    it = state["iteration"]
    t0 = time.time()
    if cfg.get("group_size", 1) > 1:
        from clat.grpo import grouped_schedule
        rows = grouped_schedule(it, cfg["episodes_per_iter"], cfg.get("schedule_seed", 0), cfg["group_size"])
    else:
        rows = rl_schedule(it, cfg["episodes_per_iter"], cfg.get("schedule_seed", 0))
    ro = collect_rollouts(policy, tok, rows, cfg["protocol"], cfg["gen"], goal_bonus=cfg["goal_bonus"],
                          policy_version=it, seed=seed * 1_000_003 + it, batch_envs=cfg["batch_envs"])
    t_roll = time.time() - t0
    gate = {}

    def actor_gate(ev_before):
        gate["phase"] = actor_phase(it, ev_before, warm, state["critic_ready_iteration"] is not None)
        return gate["phase"] == "train" or (gate["phase"] == "fail" and warm.get("on_fail", "stop") == "continue")

    upd = ppo_update(policy, opt, tok, ro, {**ppo, "seed": seed, "group_size": cfg.get("group_size", 1)}, current_version=it, log=lambda r: None,
                     actor_gate=actor_gate if warm else None)
    if not is_grpo and upd["actor_updated"] and state["critic_ready_iteration"] is None:
        state["critic_ready_iteration"] = it
        state["critic_gate_failed"] = gate.get("phase") == "fail"
    state["actor_updates"] += int(upd["actor_updated"])
    lr_used = state["lr"]
    if upd["actor_updated"] and cfg.get("lr_adapt"):
        state["lr"] = adapt_lr(lr_used, upd["kl_end"], upd["kl_stop"] is not None, ppo["target_kl"], cfg["lr_adapt"])
        for g in actor_groups:  # stage-wise multipliers of the hybrid are kept: every policy group scales alike
            g["lr"] *= state["lr"] / lr_used
    state["frozen_iterations"] += int(not upd["actor_updated"])
    mb = upd["minibatches"]
    def mean(k):
        vals = [m[k] for m in mb if m.get(k) is not None]
        return sum(vals) / len(vals) if vals else None

    state["iteration"] += 1
    state["env_steps"] += len(ro.rewards)
    state["episodes"] += len(ro.episodes)
    state["optimizer_steps"] += upd["n_optimizer_steps"]
    state["generated_tokens"] += sum(len(r) for r in ro.responses)
    state["generated_bytes"] += sum(e["response_bytes"] for e in ro.episodes)
    state["train_seconds"] += time.time() - t0
    rec = {"iteration": state["iteration"], "env_steps": state["env_steps"], "episodes": state["episodes"],
           "optimizer_steps": state["optimizer_steps"], "generated_tokens": state["generated_tokens"],
           "generated_bytes": state["generated_bytes"], "train_seconds": state["train_seconds"],
           "rollout_seconds": t_roll, "rollout_steps": len(ro.rewards), "rollout_episodes": len(ro.episodes),
           "actor_updated": upd["actor_updated"], "critic_gate": gate.get("phase"), "lr": lr_used,
           "lr_next": state["lr"], "kl_end": upd["kl_end"],
           "rollout_return_env": sum(ro.rewards_env) / len(ro.episodes),
           "rollout_return_total": sum(ro.rewards) / len(ro.episodes),
           "rollout_goal_sr": sum(e["goal_reached"] for e in ro.episodes) / len(ro.episodes),
           "rollout_invalid_rate": sum(s != "ok" for s in ro.parse_status) / len(ro.parse_status),
           "identity_max_abs_logp_diff": upd["identity"]["max_abs_logp_diff"],
           "identity_max_abs_value_diff": upd["identity"]["max_abs_value_diff"],
           "approx_kl": mean("approx_kl"), "clip_frac": mean("clip_frac"), "pg_loss": mean("pg_loss"),
           "v_loss": mean("v_loss"), "ratio_loss": mean("ratio_loss"), "bytes_per_chunk": mean("bytes_per_chunk"),
           "grad_norm": mean("grad_norm"), "max_abs_log_ratio": max((m["max_abs_log_ratio"] for m in mb), default=None),
           "kl_stop": upd["kl_stop"], "identity_mean_abs_logp_diff": upd["identity"]["mean_abs_logp_diff"],
           "identity_outliers": upd["identity"]["n_outliers"], "excluded_outliers": upd["n_excluded_outliers"],
           "value_ev_before_fit": upd["value_ev"]["before_fit"], "value_ev_after_fit": upd["value_ev"]["after_fit"]}
    if is_grpo:
        rec.update(upd["group_stats"], v_loss=None, critic_gate=None)
    rm = rollout_metrics(ro)  # the usual RL curves: per goal, with length, deaths and policy spread
    rec.update(rollout_return_env_sd=rm["return_env_sd"], rollout_len=rm["len_mean"],
               rollout_len_success=rm["len_success_mean"], rollout_len_fail=rm["len_fail_mean"],
               rollout_died=rm["died"], rollout_died_need_zero=rm["died_need_zero"],
               rollout_died_hostile_near=rm["died_hostile_near"], rollout_step_limit=rm["step_limit"],
               rollout_by_goal=rm["by_goal"], entropy_per_token=rm["entropy_per_token"],
               entropy_per_response=rm["entropy_per_response"], response_tokens_mean=rm["response_tokens_mean"],
               action_entropy=rm["action_entropy"], action_share=rm["action_share"],
               adv_mean=upd["adv_mean"], adv_std=upd["adv_std"], return_target_mean=upd["return_mean"])
    if dev.type == "cuda":
        rec["peak_vram_mb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20
    if dev_rows and state["iteration"] % cfg["dev_eval_every"] == 0:
        rec["dev"] = dev_eval()
        state["best_dev"], state["best_iteration"], is_new = pick_best(
            state["best_dev"], state["best_iteration"], (rec["dev"]["goal_sr"], rec["dev"]["return_env"]), state["iteration"])
        if is_new:
            save("best.pt")
    log(rec)
    save("last.pt")
    if gate.get("phase") == "fail" and not upd["actor_updated"]:  # on_fail = "stop"
        print(f"critic warm-up FAILED: held-out explained variance {upd['value_ev']['before_fit']} < "
              f"{warm['min_ev']} after {state['frozen_iterations']} frozen iterations; saved {last}", flush=True)
        sys.exit(3)
if not (out / "best.pt").exists():
    save("best.pt")
write_json(out / "summary.json", {"counters": state, "init": init, "smoke": args.smoke})
print("done:", out, state)
