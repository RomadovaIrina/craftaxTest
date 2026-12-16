"""Classic RL metrics: per-goal return / success / length / deaths, vitals in every step, an entropy
estimate in the PPO log, and a check that the PPO update really makes a policy better."""
import math

import pytest
import torch

from clat.data import make_manifest
from clat.evaluate import summarize_episodes
from clat.generate import generate_batch
from clat.metrics import episode_metrics
from clat.models import ActorCritic, GPT2, GPT2Config
from clat.ppo import Rollout, collect_rollouts, ppo_update, rollout_metrics
from clat.runner import run_policy_episodes
from clat.tokenization import ByteTokenizer

PROTO, GEN = {"max_steps": 3, "end_on_goal": True}, {"max_response_bytes": 48, "temperature": 1.0}


def tiny(tok, seed=0, value_hidden=16):
    torch.manual_seed(seed)
    lm = GPT2(GPT2Config(vocab_size=tok.vocab_size, n_layer=2, d_model=64, n_head=4, d_ff=128, n_ctx=2048))
    return ActorCritic(lm, value_init_seed=0, value_hidden=value_hidden)


def ep(goal, ok, n, ret, died=None, truncated=False):
    return {"goal": goal, "goal_reached": ok, "n_steps": n, "return_env": ret, "return_total": ret + (1.0 if ok else 0.0),
            "terminated_by": "goal" if ok else ("env" if died else None), "truncated": truncated,
            "death": died}


def test_metrics_per_goal_separate_return_length_and_cause_of_death():
    eps = [ep("collect_iron", True, 100, 6.0), ep("collect_iron", False, 240, 3.0, {"need_zero": True, "hostile_near": False}),
           ep("collect_iron", False, 60, 2.0, {"need_zero": False, "hostile_near": True}),
           ep("collect_iron", False, 500, 4.0, truncated=True),
           ep("place_table", True, 10, 2.0), ep("place_table", True, 12, 2.0)]
    m = episode_metrics(eps)
    iron = m["by_goal"]["collect_iron"]
    assert (iron["n"], iron["goal_sr"], iron["died"], iron["step_limit"]) == (4, 0.25, 2, 1)
    assert (iron["died_need_zero"], iron["died_hostile_near"]) == (1, 1)
    assert iron["return_env_mean"] == 3.75 and iron["return_total_mean"] == 4.0 and iron["len_mean"] == 225
    assert iron["len_success_mean"] == 100 and iron["len_fail_mean"] == pytest.approx((240 + 60 + 500) / 3)
    assert m["by_goal"]["place_table"]["len_fail_mean"] is None and m["by_goal"]["place_table"]["died"] == 0
    assert m["all"]["n"] == 6 and m["all"]["goal_sr"] == 0.5 and m["all"]["died"] == 2
    assert iron["return_env_sd"] == pytest.approx(math.sqrt(sum((x - 3.75) ** 2 for x in (6, 3, 2, 4)) / 4))
    assert list(m["by_goal"]) == ["collect_iron", "place_table"]
    old = [{k: v for k, v in e.items() if k != "death"} for e in eps]          # episodes recorded before vitals existed
    assert episode_metrics(old)["all"]["died"] == 2 and episode_metrics(old)["all"]["died_need_zero"] is None


def test_every_step_records_vitals_and_every_death_its_circumstances():
    tok = ByteTokenizer()
    eps = run_policy_episodes(tiny(tok), tok, make_manifest("synthetic", 2, goals=["place_table"], rng_seed=5), PROTO, GEN)
    s = eps[0]["steps"][0]
    assert set(s["vitals"]) == {"health", "food", "drink", "energy", "hostile_near"} and s["vitals"]["health"] == 9
    assert eps[0]["death"] is None and eps[0]["end_vitals"]["drink"] <= 9          # nobody dies in three steps
    summ = summarize_episodes(eps)
    assert summ["by_goal"]["place_table"]["n"] == 2 and summ["by_goal"]["place_table"]["died"] == 0
    assert summ["died"] == 0 and summ["step_limit"] == 2


def test_rollout_metrics_carry_goals_actions_and_an_entropy_estimate():
    tok = ByteTokenizer()
    pol = tiny(tok)
    rows = make_manifest("synthetic", 1, goals=["place_table", "collect_iron"], rng_seed=5)
    ro = collect_rollouts(pol, tok, rows, PROTO, GEN, seed=1)
    assert len(ro.actions) == len(ro.rewards) == 6
    m = rollout_metrics(ro)
    assert set(m["by_goal"]) == {"place_table", "collect_iron"} and m["by_goal"]["collect_iron"]["n"] == 1
    assert m["len_mean"] == 3 and m["died"] == 0 and m["return_env_sd"] >= 0
    n_tok = sum(len(r) for r in ro.responses)
    assert m["entropy_per_token"] == pytest.approx(-sum(ro.logp_old) / n_tok)
    assert 4.0 < m["entropy_per_token"] < math.log(tok.vocab_size) + 0.5          # an untrained model is near uniform
    assert m["entropy_per_response"] == pytest.approx(-sum(ro.logp_old) / 6)
    assert m["action_entropy"] == 0.0 and m["action_share"] == {"NOOP": 1.0}      # every response is invalid here
    assert m["response_tokens_mean"] == pytest.approx(n_tok / 6)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_ppo_update_makes_a_policy_better_on_a_task_it_can_learn(sign):
    """One-step task: reward +1 (or -1) when the first response token is an ASCII byte, about half of
    the vocabulary. With the reward the share of such tokens must go to nearly all, with the penalty
    to nearly none. A wrong sign, wrong likelihoods or a mis-wired optimiser would fail one of the two."""
    tok = ByteTokenizer()
    pol = tiny(tok, seed=3)
    opt = torch.optim.AdamW([{"params": list(pol.lm.parameters()), "lr": 1e-3},
                             {"params": list(pol.value_head.parameters()), "lr": 3e-3}])
    cfg = {"gamma": 0.99, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "ent_coef": 0.0, "epochs": 4, "minibatch": 16,
           "grad_clip": 1.0, "lambda_ratio": 0.0, "ratio_N": 4.0, "identity_tol": 1e-3, "detach_value": True,
           "value_pre_epochs": 1, "recompute_logp_old": True, "seed": 0}
    n = 128
    prompts = ["goal %d" % (i % 4) for i in range(n)]
    share = []
    for it in range(10):
        gens = generate_batch(pol, tok, prompts, max_response_bytes=1, max_new_tokens=1,
                              generators=[torch.Generator().manual_seed(1000 * it + i) for i in range(n)])
        hit = [1.0 if g.response_ids[0] < 128 else 0.0 for g in gens]
        share.append(sum(hit) / n)
        r = [sign * h for h in hit]
        ro = Rollout(prompts=[g.prompt_ids for g in gens], responses=[g.response_ids for g in gens],
                     logp_old=[g.logp_sum for g in gens], values=[g.value for g in gens], next_values=[0.0] * n,
                     rewards=r, rewards_env=r, terminated=[True] * n, episode_end=[True] * n,
                     texts=[g.text for g in gens], parse_status=["ok"] * n, policy_version=it, gen_cfg={"temperature": 1.0})
        out = ppo_update(pol, opt, tok, ro, cfg, current_version=it, log=lambda rec: None)
        assert out["adv_std"] >= 0
    assert 0.3 < share[0] < 0.6, share
    end = sum(share[-3:]) / 3
    assert (end > 0.85) if sign > 0 else (end < 0.15), share


def test_training_summary_shows_each_goal_separately():
    from clat.ppo_diag import diagnose, render

    def rec(i, sr_iron):
        cell = lambda n, sr, ret, ln, died: {"n": n, "goal_sr": sr, "return_env_mean": ret, "len_mean": ln, "died": died,  # noqa: E731
                                             "died_need_zero": died}
        return {"iteration": i, "env_steps": 1000 * i, "episodes": 20 * i, "rollout_episodes": 20, "rollout_goal_sr": 0.5,
                "rollout_return_env": 3.0, "actor_updated": True, "approx_kl": 0.01, "clip_frac": 0.1, "lr": 1e-5,
                "entropy_per_token": 1.0 - 0.01 * i,
                "rollout_by_goal": {"place_table": cell(10, 1.0, 2.0, 10, 0), "collect_iron": cell(10, sr_iron, 4.0, 230, 8)}}
    recs = [rec(i, 0.2 if i <= 3 else 0.4) for i in range(1, 7)]
    d = diagnose(recs)
    assert d["by_goal"]["first"]["collect_iron"] == {"n": 30, "goal_sr": pytest.approx(0.2), "return_env": 4.0, "len": 230,
                                                     "died": 24, "died_need_zero": 24}
    assert d["by_goal"]["last"]["collect_iron"]["goal_sr"] == pytest.approx(0.4)
    text = render("x", d, recs)
    assert "## Per goal" in text and "| collect_iron | 30 -> 30 | 0.20 -> 0.40 |" in text and "0.980 -> 0.950" in text
    old = [{k: v for k, v in r.items() if k not in ("rollout_by_goal", "entropy_per_token")} for r in recs]
    assert "## Per goal" not in render("x", diagnose(old), old)                # logs of the earlier runs still render
