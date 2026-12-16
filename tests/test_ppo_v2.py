"""Second PPO revision: two-layer critic, frozen-actor warm-up gated on held-out critic quality,
critic fitted on cached features, several passes stopped by the KL limit."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clat.data import make_manifest  # noqa: E402
from clat.models import ActorCritic  # noqa: E402
from clat.models.gpt2 import GPT2, GPT2Config, make_value_head, value_head_from_state  # noqa: E402
from clat.ppo import (actor_phase, adapt_lr, collect_rollouts, explained_variance, fit_value_head,  # noqa: E402
                      ppo_update)
from clat.tokenization import ByteTokenizer  # noqa: E402

CFG = {"gamma": 0.99, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "ent_coef": 0.0, "epochs": 1,
       "minibatch": 2, "grad_clip": 1.0, "lambda_ratio": 0.0, "ratio_N": 4.0, "identity_tol": 1e-3,
       "detach_value": True, "value_pre_epochs": 2, "recompute_logp_old": True}


def tiny_policy(tok, value_hidden=16):
    torch.manual_seed(0)
    lm = GPT2(GPT2Config(vocab_size=tok.vocab_size, n_layer=2, d_model=64, n_head=4, d_ff=128, n_ctx=2048))
    return ActorCritic(lm, value_init_seed=0, value_hidden=value_hidden)


@pytest.fixture(scope="module")
def rollout():
    tok = ByteTokenizer()
    pol = tiny_policy(tok)
    rows = make_manifest("synthetic", 2, goals=["place_table"], rng_seed=5)
    ro = collect_rollouts(pol, tok, rows, {"max_steps": 4, "end_on_goal": True},
                          {"max_response_bytes": 48, "temperature": 1.0}, seed=1)
    return tok, pol, ro


def lm_state(pol):
    return [p.detach().clone() for p in pol.lm.parameters()]


def head_state(pol):
    return [p.detach().clone() for p in pol.value_head.parameters()]


def changed(before, after):
    return any(not torch.equal(a, b) for a, b in zip(before, after))


# --------------------------------------------------------------------------- critic head

def test_two_layer_critic_starts_near_zero_and_is_reproducible():
    a, b, c = make_value_head(64, 16, 0), make_value_head(64, 16, 0), make_value_head(64, 16, 1)
    assert [tuple(p.shape) for p in a.parameters()] == [(16, 64), (16,), (1, 16), (1,)]
    x = torch.randn(50, 64)
    assert a(x).abs().max() < 0.2                      # a fresh critic predicts about zero
    assert torch.equal(a(x), b(x)) and not torch.equal(a(x), c(x))
    lin = make_value_head(64, 0, 0)                    # hidden 0 = the single linear layer of the first runs
    assert [tuple(p.shape) for p in lin.parameters()] == [(1, 64), (1,)]


def test_default_critic_is_unchanged_from_the_first_runs():
    tok = ByteTokenizer()
    old = tiny_policy(tok, value_hidden=0).value_head
    g = torch.Generator().manual_seed(0)
    assert torch.equal(old.weight, torch.empty(1, 64).normal_(0.0, 0.01, generator=g)) and float(old.bias) == 0.0


def test_critic_is_rebuilt_from_a_checkpoint_whatever_its_shape():
    for hidden in (0, 16):
        src = make_value_head(64, hidden, 3)
        dst = value_head_from_state(64, src.state_dict())
        x = torch.randn(5, 64)
        assert torch.equal(src(x), dst(x))


def test_critic_fit_on_cached_features_learns_and_reports():
    torch.manual_seed(0)
    feats = torch.randn(400, 64)
    target = torch.tanh(feats[:, 0]) * 2 + feats[:, 1]
    head = make_value_head(64, 32, 0)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    before = explained_variance(head(feats).squeeze(-1).detach(), target)
    n = fit_value_head(head, opt, feats, target, epochs=30, minibatch=32, generator=torch.Generator().manual_seed(0))
    after = explained_variance(head(feats).squeeze(-1).detach(), target)
    assert n == 30 * 13 and before < 0.1 and after > 0.8


# --------------------------------------------------------------------------- frozen actor

def test_frozen_iteration_trains_the_critic_and_leaves_the_policy_alone(rollout):
    tok, pol, ro = rollout
    pol = copy.deepcopy(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3)
    lm0, head0 = lm_state(pol), head_state(pol)
    res = ppo_update(pol, opt, tok, ro, CFG, current_version=0, log=lambda *_: None, actor_gate=lambda ev: False)
    assert res["actor_updated"] is False and res["minibatches"] == [] and res["n_optimizer_steps"] == 0
    assert not changed(lm0, lm_state(pol)) and changed(head0, head_state(pol))
    assert res["value_ev"]["after_fit"] is not None


def test_gate_is_asked_with_the_held_out_critic_quality(rollout):
    tok, pol, ro = rollout
    pol = copy.deepcopy(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
    seen = []
    lm0 = lm_state(pol)
    res = ppo_update(pol, opt, tok, ro, CFG, current_version=0, log=lambda *_: None,
                     actor_gate=lambda ev: seen.append(ev) or True)
    assert seen == [res["value_ev"]["before_fit"]]     # scored before this rollout was used to fit the critic
    assert res["actor_updated"] is True and changed(lm0, lm_state(pol)) and len(res["minibatches"]) == 4


def test_critic_fit_never_moves_the_policy_even_without_a_gate(rollout):
    tok, pol, ro = rollout
    pol = copy.deepcopy(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-3)
    lm0 = lm_state(pol)
    ppo_update(pol, opt, tok, ro, {**CFG, "epochs": 0}, current_version=0, log=lambda *_: None)
    assert not changed(lm0, lm_state(pol))


def test_advantages_can_come_from_the_critic_before_the_fit(rollout):
    tok, pol, ro = rollout
    out = {}
    for mode in ("before_fit", "after_fit"):
        p = copy.deepcopy(pol)
        opt = torch.optim.AdamW(p.parameters(), lr=1e-2)
        out[mode] = ppo_update(p, opt, tok, ro, {**CFG, "advantages": mode, "value_pre_epochs": 20},
                               current_version=0, log=lambda *_: None)
    assert out["before_fit"]["adv_mean"] != pytest.approx(out["after_fit"]["adv_mean"])
    with pytest.raises(ValueError):
        ppo_update(copy.deepcopy(pol), torch.optim.AdamW(pol.parameters()), tok, ro, {**CFG, "advantages": "nonsense"},
                   current_version=0, log=lambda *_: None)


# --------------------------------------------------------------------------- the warm-up rule

WARM = {"min_iters": 2, "max_iters": 4, "min_ev": 0.5, "on_fail": "stop"}


@pytest.mark.parametrize("it, ev, ready, expect", [
    (0, 0.9, False, "frozen"),      # always at least min_iters frozen iterations
    (1, 0.9, False, "frozen"),
    (2, 0.5, False, "train"),       # good enough on a rollout it has not been fitted on
    (2, 0.49, False, "frozen"),
    (3, None, False, "frozen"),     # undefined quality is not a pass
    (4, 0.49, False, "fail"),       # max_iters frozen iterations were not enough
    (4, 0.6, False, "train"),
    (9, -1.0, True, "train"),       # once released the actor stays released
])
def test_actor_phase(it, ev, ready, expect):
    assert actor_phase(it, ev, WARM, ready) == expect


def test_actor_phase_without_a_warmup_or_without_a_threshold():
    assert actor_phase(0, None, None, False) == "train"                      # first runs: no frozen phase
    assert actor_phase(1, None, {"min_iters": 2, "max_iters": 2, "min_ev": None}, False) == "frozen"
    assert actor_phase(2, None, {"min_iters": 2, "max_iters": 2, "min_ev": None}, False) == "train"


# --------------------------------------------------------------------------- several passes, KL limit

def test_kl_limit_stops_the_remaining_passes(rollout):
    tok, pol, ro = rollout
    pol = copy.deepcopy(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=3e-2)   # absurdly large: the policy runs away at once
    res = ppo_update(pol, opt, tok, ro, {**CFG, "epochs": 5, "target_kl": 0.02, "accum": 1}, current_version=0,
                     log=lambda *_: None)
    assert res["kl_stop"] is not None and len(res["minibatches"]) < 5 * 4
    assert res["kl_stop"]["approx_kl"] > 0.02


def test_kl_limit_is_judged_on_a_wide_window_when_asked(rollout):
    # 64 samples were too few for the hybrid: a few outlier responses stopped updates whose mean KL was tiny
    tok, pol, ro = rollout
    runs = {}
    for name, extra in (("narrow", {}), ("wide", {"kl_window": 9})):
        p = copy.deepcopy(pol)
        opt = torch.optim.AdamW(p.parameters(), lr=3e-2)
        runs[name] = ppo_update(p, opt, tok, ro, {**CFG, "epochs": 5, "target_kl": 0.02, "accum": 1, **extra},
                                current_version=0, log=lambda *_: None)
    # the stop is decided on the 9th minibatch at the earliest, i.e. after 8 were applied
    assert len(runs["narrow"]["minibatches"]) < 8 <= len(runs["wide"]["minibatches"])
    assert runs["wide"]["kl_end"] is not None and runs["narrow"]["kl_end"] is not None


@pytest.mark.parametrize("kl, stopped, expect", [
    (0.004, False, 1.5e-5),     # far below the limit: the step was too timid
    (None, False, 1.5e-5),
    (0.015, False, 1e-5),       # in the band: keep
    (0.03, False, 1e-5 / 1.5),  # over the limit at the end of the update
    (0.001, True, 1e-5 / 1.5),  # cut short by the limit: smaller steps, so the whole rollout gets used
])
def test_step_size_follows_the_measured_kl(kl, stopped, expect):
    rule = {"factor": 1.5, "min": 1e-6, "max": 1e-4}
    assert adapt_lr(1e-5, kl, stopped, 0.02, rule) == pytest.approx(expect)


def test_step_size_stays_inside_its_bounds_and_is_fixed_without_a_rule():
    rule = {"factor": 1.5, "min": 8e-6, "max": 1.2e-5}
    assert adapt_lr(1e-5, 0.0, False, 0.02, rule) == pytest.approx(1.2e-5)
    assert adapt_lr(1e-5, 1.0, True, 0.02, rule) == pytest.approx(8e-6)
    assert adapt_lr(1e-5, 0.0, False, 0.02, None) == 1e-5


# --------------------------------------------------------------------------- configs and run script

def test_v2_configs_differ_only_in_the_model():
    a = json.loads((ROOT / "configs/ppo_v2_r2_gpt2.json").read_text())
    b = json.loads((ROOT / "configs/ppo_v2_r1_hybrid.json").read_text())
    drop = ("_note", "name", "init_ckpt")
    assert {k: v for k, v in a.items() if k not in drop} == {k: v for k, v in b.items() if k not in drop}
    assert a["name"] == "r2_gpt2_ppo_v2" and b["name"] == "r1_hybrid_ppo_v2"
    assert a["dev_manifest"] == "manifests/dev.json"
    p, w = a["ppo"], a["critic_warmup"]
    assert a["value_hidden"] > 0 and p["detach_value"] is True          # critic gradient never reaches the LM
    assert p["epochs"] == 3 and p["target_kl"] == 0.02 and p["advantages"] == "before_fit"
    assert w["min_iters"] >= 1 and w["max_iters"] >= w["min_iters"] and w["on_fail"] in ("stop", "continue")
    assert p["kl_window"] * p["minibatch"] >= 1000                     # the KL limit is judged on >= 1,000 samples
    assert a["lr_adapt"]["min"] <= p["lr"] <= a["lr_adapt"]["max"]


def sh(tmp_path, *args, **env):
    e = {**os.environ, "DRY": "1", "R": str(tmp_path / "out"), "PY": Path(sys.executable).as_posix(), **env}
    return subprocess.run(["bash", str(ROOT / "run_ppo_v2.sh"), *args], capture_output=True, text=True, env=e, cwd=ROOT)


def dry(p):
    return {l.split()[1].rstrip(":"): l for l in p.stdout.splitlines() if l.startswith("DRY ")}


def test_dev_check_never_touches_the_final_maps(tmp_path):
    p = sh(tmp_path, "dev")
    d = dry(p)
    assert list(d) == ["ppo_v2_r2", "diag_v2_r2"], p.stdout + p.stderr
    assert "eval_final" not in p.stdout and "final_eval" not in p.stdout
    assert "configs/ppo_v2_r2_gpt2.json" in d["ppo_v2_r2"] and "pretrain/gpt2_s0/best.pt" in d["ppo_v2_r2"]
    assert "budget_env_steps=200000" in d["ppo_v2_r2"]


def test_final_mode_runs_the_hybrid_and_evaluates_both_checkpoints_of_both_runs(tmp_path):
    d = dry(sh(tmp_path, "final", PPO_STEPS="1234"))
    assert list(d) == ["ppo_v2_r2", "diag_v2_r2", "ppo_v2_r1", "diag_v2_r1", "eval_v2_r2_post_last", "eval_v2_r2_post",
                       "eval_v2_r1_post_last", "eval_v2_r1_post", "stats_v2_deaths"]
    assert "seed=0" in d["ppo_v2_r2"] and "death_causes.py" in d["stats_v2_deaths"]
    assert "budget_env_steps=1234" in d["ppo_v2_r2"] and "budget_env_steps=1234" in d["ppo_v2_r1"]
    assert "r1_hybrid_ppo_v2_s0/last.pt" in d["eval_v2_r1_post_last"] and "configs/eval_final.json" in d["eval_v2_r1_post_last"]


def test_a_second_seed_is_its_own_run_and_only_in_dev_mode(tmp_path):
    p = sh(tmp_path, "dev", SEED="1")
    d = dry(p)
    assert list(d) == ["ppo_v2_r2_s1", "diag_v2_r2_s1"], p.stdout + p.stderr
    assert "seed=1" in d["ppo_v2_r2_s1"] and "r2_gpt2_ppo_v2_s1/log.jsonl" in d["diag_v2_r2_s1"]
    assert "eval_final" not in p.stdout and "final_eval" not in p.stdout
    assert sh(tmp_path, "final", SEED="1").returncode != 0 and sh(tmp_path, "dev", SEED="x").returncode != 0


def test_run_script_needs_an_explicit_mode(tmp_path):
    p = sh(tmp_path)
    assert p.returncode != 0 and "dev" in p.stdout + p.stderr and "final" in p.stdout + p.stderr


def test_final_refuses_to_reuse_dev_run_with_different_budget(tmp_path):
    out = tmp_path / "out"
    marks = out / ".stages"
    marks.mkdir(parents=True)
    (marks / "ppo_v2_r2.ok").touch()
    (marks / "diag_v2_r2.ok").touch()
    run = out / "ppo_v2" / "r2_gpt2_ppo_v2_s0"
    run.mkdir(parents=True)
    cfg = json.loads((ROOT / "configs/ppo_v2_r2_gpt2.json").read_bytes())
    cfg.update(init_ckpt=f"{out.as_posix()}/pretrain/gpt2_s0/best.pt", out_root=f"{out.as_posix()}/ppo_v2",
               budget_env_steps=10000)
    (run / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    p = sh(tmp_path, "final", R=out.as_posix(), DRY="0", PPO_STEPS="200000")

    assert p.returncode != 0 and "Cannot reuse ppo_v2_r2" in p.stdout + p.stderr
    assert not (out / "logs" / "ppo_v2_r1.log").exists()


def test_failed_training_returns_nonzero_with_partial_archive(tmp_path):
    p = sh(tmp_path, "dev", DRY="0", PY="false")

    assert p.returncode != 0
    assert "MISSING: ppo_v2_r2" in p.stdout and "done (dev)" not in p.stdout
    assert (tmp_path / "out" / "results_ppo_v2.tar.gz").is_file(), p.stdout + p.stderr


# --------------------------------------------------------------------------- reading a training log

def test_diagnosis_compares_first_and_last_iterations_with_their_uncertainty():
    from clat.ppo_diag import diagnose, render
    recs = [{"iteration": 0, "env_steps": 0, "dev": {"goal_sr": 0.7, "n": 50}}]
    for i in range(1, 9):
        recs.append({"iteration": i, "env_steps": 1000 * i, "rollout_goal_sr": 0.6 if i <= 4 else 0.8,
                     "rollout_return_env": 3.0, "rollout_episodes": 100, "approx_kl": 0.01 if i > 2 else None,
                     "clip_frac": 0.1 if i > 2 else None, "kl_stop": None, "actor_updated": i > 2,
                     "value_ev_before_fit": 0.1 * i, "value_ev_after_fit": 0.1 * i + 0.05, "identity_outliers": 0})
    d = diagnose(recs, window=3)
    assert d["frozen_iterations"] == 2 and d["actor_updates"] == 6
    assert d["first"]["goal_sr"] == pytest.approx(0.6) and d["last"]["goal_sr"] == pytest.approx(0.8)
    assert d["first"]["episodes"] == 300 and d["last"]["episodes"] == 300
    assert d["delta_goal_sr"] == pytest.approx(0.2)
    assert d["delta_se"] == pytest.approx((0.6 * 0.4 / 300 + 0.8 * 0.2 / 300) ** 0.5)
    assert d["first_window_is_start_policy"] is True   # 2 frozen + the first unfrozen rollout
    text = render("r2", d, recs)
    assert "0.60" in text and "0.80" in text and "frozen" in text
