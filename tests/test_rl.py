"""Ratio loss, GAE, composite-response PPO likelihoods, value timing, and a PPO update."""
import math

import pytest
import torch

from clat.data import make_manifest
from clat.losses import ratio_loss, ratio_loss_from_aux
from clat.models import ActorCritic, GPT2, GPT2Config
from clat.ppo import collect_rollouts, gae, normalize, ppo_update, sequence_logprobs
from clat.tokenization import ByteTokenizer


# --------------------------------------------------------------------------- ratio loss

def test_ratio_loss_matches_formula_and_ignores_padding():
    N = 4.0
    mask = torch.tensor([[1, 0, 0, 1, 0, 1, 1, 1]], dtype=torch.bool)  # last 3 = padding
    prob = torch.tensor([[1.0, 0.2, 0.1, 0.7, 0.3, 0.9, 0.9, 0.9]], requires_grad=True)
    valid = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    F_, G = 2 / 5, (1.0 + 0.2 + 0.1 + 0.7 + 0.3) / 5
    expect = N / (N - 1) * ((N - 1) * F_ * G + (1 - F_) * (1 - G))
    loss = ratio_loss(mask, prob, valid, N)
    assert math.isclose(float(loss), expect, rel_tol=1e-6)
    # changing padded entries changes nothing
    prob2 = prob.detach().clone()
    prob2[0, 5:] = 0.0
    mask2 = mask.clone()
    mask2[0, 5:] = False
    assert math.isclose(float(ratio_loss(mask2, prob2, valid, N)), expect, rel_tol=1e-6)
    loss.backward()
    g = prob.grad[0]
    assert torch.isfinite(g).all() and (g[:5] != 0).all() and (g[5:] == 0).all()


@pytest.mark.parametrize("F_,G,expect", [(0.25, 0.25, 1.0), (1.0, 1.0, 4.0), (0.0, 0.0, 4 / 3)])
def test_ratio_loss_edge_cases(F_, G, expect):
    n = 8
    k = int(F_ * n)
    mask = torch.zeros(1, n, dtype=torch.bool)
    mask[0, :k] = True
    prob = torch.full((1, n), G)
    assert math.isclose(float(ratio_loss(mask, prob, torch.ones(1, n, dtype=torch.bool), 4.0)), expect, rel_tol=1e-6)


def test_ratio_loss_requires_router():
    with pytest.raises(ValueError):
        ratio_loss_from_aux({}, torch.ones(1, 3, dtype=torch.bool), 4.0)
    with pytest.raises(ValueError):
        ratio_loss(torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 2), torch.ones(1, 2, dtype=torch.bool), 1.0)


# --------------------------------------------------------------------------- GAE

def test_gae_terminal_truncated_and_no_cross_episode():
    g, lam = 0.9, 0.5
    # episode A: 2 steps, terminates; episode B: 2 steps, truncated (bootstrap from V(final)=10)
    r = [1.0, 2.0, 0.5, 1.0]
    v = [0.5, 1.0, 2.0, 3.0]
    nv = [1.0, 99.0, 3.0, 10.0]  # nv[1]=99 must be ignored (terminal)
    term = [False, True, False, False]
    end = [False, True, False, True]
    adv, ret = gae(r, v, nv, term, end, g, lam)
    d1 = 2.0 - 1.0  # terminal: no bootstrap
    d0 = 1.0 + g * 1.0 - 0.5
    a1, a0 = d1, d0 + g * lam * d1
    d3 = 1.0 + g * 10.0 - 3.0  # truncated: bootstrap from final observation
    d2 = 0.5 + g * 3.0 - 2.0
    a3, a2 = d3, d2 + g * lam * d3
    assert torch.allclose(adv, torch.tensor([a0, a1, a2, a3], dtype=torch.float64))
    assert torch.allclose(ret, adv + torch.tensor(v, dtype=torch.float64))
    # episode A's advantages are unaffected by anything in episode B
    adv2, _ = gae(r[:2] + [100.0, -50.0], v, nv, term, end, g, lam)
    assert torch.equal(adv2[:2], adv[:2])


def test_normalize_single_sample_is_finite():
    assert torch.isfinite(normalize(torch.tensor([3.0]))).all()
    assert torch.isfinite(normalize(torch.tensor([2.0, 2.0]))).all()


# --------------------------------------------------------------------------- PPO

def tiny_policy(tok):
    torch.manual_seed(0)
    lm = GPT2(GPT2Config(vocab_size=tok.vocab_size, n_layer=2, d_model=64, n_head=4, d_ff=128, n_ctx=2048))
    return ActorCritic(lm, value_init_seed=0)


@pytest.fixture(scope="module")
def rollout():
    tok = ByteTokenizer()
    pol = tiny_policy(tok)
    rows = make_manifest("synthetic", 1, goals=["place_table"], rng_seed=5)
    proto = {"max_steps": 4, "end_on_goal": True}
    ro = collect_rollouts(pol, tok, rows, proto, {"max_response_bytes": 48, "temperature": 1.0}, seed=1)
    return tok, pol, ro


def test_recomputed_logprobs_match_rollout(rollout):
    tok, pol, ro = rollout
    assert len(ro.rewards) == 4 and ro.episode_end[-1]
    with torch.no_grad():
        out = sequence_logprobs(pol, tok.pad_id, ro.prompts, ro.responses)
    old = torch.tensor(ro.logp_old)
    assert (out["logp"] - old).abs().max() < 1e-3, (out["logp"], old)  # complete sums, fp32
    assert torch.allclose((out["logp"] - old).exp(), torch.ones_like(old), atol=1e-3)
    assert all(lp < 0 for lp in ro.logp_old)  # sums over many tokens: strictly negative
    assert torch.allclose(out["values"], torch.tensor(ro.values), atol=1e-5)
    # random untrained model: responses are almost surely invalid -> fallback NOOP, still samples
    assert len(ro.parse_status) == len(ro.responses)


def test_value_is_read_before_response(rollout):
    tok, pol, ro = rollout
    p = ro.prompts[0]
    r1, r2 = ro.responses[0], [tok.encode("x")[0]] * 7 + [tok.eos_id]
    with torch.no_grad():
        a = sequence_logprobs(pol, tok.pad_id, [p, p], [r1, r2])
    assert torch.allclose(a["values"][0], a["values"][1], atol=1e-6)
    assert not torch.isclose(a["logp"][0], a["logp"][1])


def test_ppo_update_runs_and_rejects_stale_rollouts(rollout):
    tok, pol, ro = rollout
    import copy
    pol = copy.deepcopy(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
    cfg = {"gamma": 0.99, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "ent_coef": 0.0, "epochs": 2,
           "minibatch": 2, "grad_clip": 1.0, "lambda_ratio": 0.0, "ratio_N": 4.0, "identity_tol": 1e-3}
    before = [p.detach().clone() for p in pol.parameters()]
    res = ppo_update(pol, opt, tok, ro, cfg, current_version=0, log=lambda *_: None)
    assert res["identity"]["max_abs_logp_diff"] < 1e-3
    assert all(s["finite"] for s in res["minibatches"]) and len(res["minibatches"]) == 4
    assert any(not torch.equal(a, b) for a, b in zip(before, pol.parameters()))
    # first minibatch of epoch 0 is evaluated at the rollout policy -> ratio == 1, kl ~ 0
    assert res["minibatches"][0]["max_abs_log_ratio"] < 1e-3
    with pytest.raises(ValueError):
        ppo_update(pol, opt, tok, ro, cfg, current_version=1, log=lambda *_: None)
    with pytest.raises(ValueError):  # GPT-2 has no router: ratio loss must not silently be 0
        ppo_update(pol, opt, tok, ro, {**cfg, "lambda_ratio": 0.03, "identity_tol": 10.0}, current_version=0,
                   log=lambda *_: None)


def test_stopped_partial_accumulation_not_counted(rollout):
    import copy
    tok, pol, ro = rollout
    pol = copy.deepcopy(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
    actual = []
    opt.register_step_post_hook(lambda *_: actual.append(1))
    cfg = dict(gamma=.99, gae_lambda=.95, clip=.2, vf_coef=.5, epochs=1,
               minibatch=1, grad_clip=1., identity_tol=1e-3, accum=3,
               kl_window=2, target_kl=-1., lambda_ratio=0.)
    res = ppo_update(pol, opt, tok, ro, cfg, current_version=0, log=lambda *_: None)
    assert res["kl_stop"] and len(res["minibatches"]) == 1
    assert res["n_optimizer_steps"] == len(actual) == 0


def test_explained_variance():
    from clat.ppo import explained_variance
    r = [0.0, 1.0, 2.0, 3.0]
    assert explained_variance(r, r) == pytest.approx(1.0)
    assert explained_variance([1.5] * 4, r) == pytest.approx(0.0)
    assert explained_variance([3.0, 2.0, 1.0, 0.0], r) < 0
    assert explained_variance([1.0], [1.0]) is None and explained_variance([1.0, 2.0], [5.0, 5.0]) is None


def test_ppo_update_reports_critic_quality(rollout):
    import copy
    tok, pol, ro = rollout
    pol = copy.deepcopy(pol)
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
    cfg = {"gamma": 0.99, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "ent_coef": 0.0, "epochs": 1,
           "minibatch": 2, "grad_clip": 1.0, "lambda_ratio": 0.0, "ratio_N": 4.0, "identity_tol": 1e-3,
           "detach_value": True, "value_pre_epochs": 1}
    res = ppo_update(pol, opt, tok, ro, cfg, current_version=0, log=lambda *_: None)
    assert set(res["value_ev"]) == {"before_fit", "after_fit"}
    assert all(v is None or v <= 1.0 for v in res["value_ev"].values())


def test_dev_selection_keeps_the_start_as_a_candidate():
    from clat.ppo import pick_best
    assert pick_best(None, None, (0.72, 3.3), 0) == ([0.72, 3.3], 0, True)       # the start is the first candidate
    assert pick_best([0.72, 3.3], 0, (0.72, 3.3), 5) == ([0.72, 3.3], 0, False)  # a tie does not replace it
    assert pick_best([0.72, 3.3], 0, (0.68, 9.0), 5) == ([0.72, 3.3], 0, False)
    assert pick_best([0.72, 3.3], 0, (0.76, 3.0), 10) == ([0.76, 3.0], 10, True)
