"""GPT-2 + H-Net hybrid: official routing/chunk/dechunk code, causality through chunking,
padding isolation, router gradient paths, generation and PPO likelihood identity.

On a machine without the Mamba2/FlashAttention kernels these tests run with the
``reference`` outer mixer (a causal GRU test double) and the reference EMA kernel. Set
``CLAT_OUTER=mamba2`` on the NVIDIA server to run the same tests against the official stack."""
import copy
import math
import os

import pytest
import torch

from clat.generate import generate_batch
from clat.models import ActorCritic, build_model, hnet_official
from clat.models.hnet_official import ssd_scan_reference
from clat.ppo import Rollout, ppo_update, sequence_logprobs
from clat.sft import Example, collate, encode_example, param_groups, response_loss
from clat.tokenization import ByteTokenizer

OUTER = os.environ.get("CLAT_OUTER", "reference")
DEV = "cuda" if OUTER == "mamba2" else "cpu"
TOL = 1e-4 if DEV == "cpu" else 2e-3  # fp32; GPU kernels are not bit-reproducible across batch shapes
# The fused CUDA convolution requires the Mamba projection stride to be divisible by 8.
# With expand=2 and 64-wide heads, the production width of 256 gives 8 heads.
CFG = dict(outer_backend=OUTER, d_outer=256 if DEV == "cuda" else 64, d_inner=256 if DEV == "cuda" else 96,
           n_layer=2, n_head=4, d_ff=128, n_enc=1, n_dec=1,
           n_chunk_ctx=512, n_ctx=1024, ssm={"d_conv": 4, "expand": 2, "d_state": 32, "chunk_size": 256})


def make(seed=0, **over):
    torch.manual_seed(seed)
    m = build_model("hybrid", {**CFG, **over}).to(DEV)
    # the official init makes all positions look alike to the router; perturb q/k so that
    # boundaries are data dependent and the tests exercise non-trivial chunkings
    with torch.no_grad():
        m.routing_module.q_proj_layer.weight.add_(0.5 * torch.randn_like(m.routing_module.q_proj_layer.weight))
        m.routing_module.k_proj_layer.weight.add_(0.5 * torch.randn_like(m.routing_module.k_proj_layer.weight))
    return m


def test_official_dc_source_is_used():
    dc = hnet_official.official_dc()
    assert "third_party" in dc.__file__.replace("\\", "/") and dc.__file__.endswith("dc.py")
    m = make()
    assert type(m.routing_module).__module__ == "hnet.modules.dc"
    assert type(m.chunk_layer).__name__ == "ChunkLayer" and type(m.dechunk_layer).__name__ == "DeChunkLayer"
    assert hnet_official.BACKEND == ("official" if OUTER == "mamba2" else "cpu-reference")


def test_reference_ema_kernel_matches_definition():
    """DeChunkLayer's kernel call computes out_k = p_k z_k + (1 - p_k) out_{k-1}."""
    torch.manual_seed(0)
    b, l, d, hd = 2, 7, 64, 32
    z = torch.randn(b, l, d, dtype=torch.float64)
    p = torch.rand(b, l, dtype=torch.float64).clamp(1e-4, 1 - 1e-4)
    dt = torch.log(1 / (1 - p))
    out = ssd_scan_reference((z / dt[..., None]).view(b, l, d // hd, hd), dt[..., None].expand(b, l, d // hd),
                             -torch.ones(d // hd, dtype=torch.float64), p[..., None, None],
                             torch.ones_like(p)[..., None, None]).reshape(b, l, d)
    ref, prev = [], torch.zeros(b, d, dtype=torch.float64)
    for k in range(l):
        prev = p[:, k, None] * z[:, k] + (1 - p[:, k, None]) * prev
        ref.append(prev)
    assert torch.allclose(out, torch.stack(ref, 1), atol=1e-10)


def test_param_report_sums_and_lr_groups():
    m = make(lr_multiplier=[2.0, 1.0])
    rep = m.param_report()
    assert rep["total"] == sum(p.numel() for p in m.parameters())
    groups = param_groups(m, base_lr=1e-3, weight_decay=0.01)
    assert sorted({g["lr"] for g in groups}) == [1e-3, 2e-3]
    assert sum(len(g["params"]) for g in groups) == len(list(m.parameters()))
    inner = {id(p) for p in m.inner.parameters()}
    for g in groups:
        assert all((id(p) in inner or p is m.pad_dimension) == (g["lr"] == 1e-3) for p in g["params"])


def test_boundaries_are_data_dependent_and_first_is_forced():
    m = make().eval()
    ids = torch.randint(0, 256, (3, 120), device=DEV)
    with torch.no_grad():
        mask, prob = m(ids)["aux"]["router"][0]
    assert mask[:, 0].all() and torch.allclose(prob[:, 0], torch.ones(3, device=DEV))
    assert 1 < int(mask[0].sum()) < 120  # neither one chunk nor every byte
    assert not torch.equal(mask[0], mask[1])


def test_causality_through_chunking_and_dechunking():
    m = make().eval()
    a = torch.randint(0, 256, (1, 160), device=DEV)
    b = a.clone()
    b[0, 100:] = torch.randint(0, 256, (60,), device=DEV)
    with torch.no_grad():
        oa, ob = m(a), m(b)
    assert not torch.equal(oa["aux"]["router"][0][0][0, 100:], ob["aux"]["router"][0][0][0, 100:])
    assert torch.allclose(oa["logits"][0, :100], ob["logits"][0, :100], atol=TOL)
    assert torch.equal(oa["aux"]["router"][0][0][0, :100], ob["aux"]["router"][0][0][0, :100])
    assert not torch.allclose(oa["logits"][0, 100:], ob["logits"][0, 100:], atol=TOL)


def test_padding_does_not_change_valid_logits_router_or_loss():
    tok = ByteTokenizer()
    m = make().eval()
    ex = [Example("short prompt", "<reasoning>r</reasoning><action>DO</action>", "e", 0),
          Example("a much longer prompt " * 9, "<reasoning>long reason here</reasoning><action>NOOP</action>", "e", 1)]
    enc = [encode_example(tok, e) for e in ex]
    with torch.no_grad():
        alone = [m(torch.tensor([e["ids"]], device=DEV)) for e in enc]
        b = collate(enc, tok.pad_id)
        both = m(b["ids"].to(DEV), b["attn"].to(DEV))
        for i, e in enumerate(enc):
            n = len(e["ids"])
            assert torch.allclose(both["logits"][i, :n], alone[i]["logits"][0], atol=TOL)
            assert torch.equal(both["aux"]["router"][0][0][i, :n], alone[i]["aux"]["router"][0][0][0])
            assert not both["aux"]["router"][0][0][i, n:].any()  # no boundaries in padding
            assert int(both["aux"]["n_chunks"][i]) == int(alone[i]["aux"]["n_chunks"][0])
        _, s_both = response_loss(m, b, {"alpha": 0.03, "N": 4.0})
        s_alone = [response_loss(m, collate([e], tok.pad_id))[1] for e in enc]
    assert math.isclose(s_both["nll_sum"], sum(s["nll_sum"] for s in s_alone), rel_tol=1e-4)
    assert s_both["chunks_prompt"] == sum(s["chunks_prompt"] for s in s_alone)
    assert s_both["chunks_resp"] == sum(s["chunks_resp"] for s in s_alone)


def test_router_receives_task_and_ratio_gradients_separately():
    tok = ByteTokenizer()
    m = make()
    ex = [Example("observe the map and act " * 3, "<reasoning>go east now</reasoning><action>RIGHT</action>", "e", i)
          for i in range(3)]
    b = collate([encode_example(tok, e) for e in ex], tok.pad_id)
    q = m.routing_module.q_proj_layer.weight

    loss, _ = response_loss(m, b)  # task loss only
    m.zero_grad()
    loss.backward()
    g_task = q.grad.clone()
    assert torch.isfinite(g_task).all() and g_task.abs().sum() > 0

    from clat.losses import ratio_loss_from_aux
    out = m(b["ids"].to(DEV), b["attn"].to(DEV))
    rl = ratio_loss_from_aux(out["aux"], b["attn"].to(DEV), 4.0)
    m.zero_grad()
    rl.backward()
    g_ratio = q.grad.clone()
    assert torch.isfinite(g_ratio).all() and g_ratio.abs().sum() > 0
    assert m.inner.blocks[0].qkv.weight.grad is None  # the ratio term touches router + encoder only
    assert not torch.allclose(g_task, g_ratio)


def test_batched_generation_is_batch_independent_and_matches_teacher_forcing():
    tok = ByteTokenizer()
    pol = ActorCritic(make(), value_init_seed=0).to(DEV).eval()
    prompts = ["first prompt", "a second, rather longer prompt text", "third"]
    gens = lambda: [torch.Generator().manual_seed(100 + i) for i in range(3)]  # noqa: E731
    cfg = dict(max_response_bytes=40, temperature=1.0)
    batch = generate_batch(pol, tok, prompts, generators=gens(), **cfg)
    solo = [generate_batch(pol, tok, [p], generators=[g], **cfg)[0] for p, g in zip(prompts, gens())]
    for a, b in zip(batch, solo):
        assert a.response_ids == b.response_ids and abs(a.logp_sum - b.logp_sum) < 100 * TOL
        assert abs(a.value - b.value) < TOL and a.n_chunks_prompt == b.n_chunks_prompt
    with torch.no_grad():
        tf = sequence_logprobs(pol, tok.pad_id, [g.prompt_ids for g in batch], [g.response_ids for g in batch])
    old = torch.tensor([g.logp_sum for g in batch], device=DEV)
    assert (tf["logp"] - old).abs().max() < 100 * TOL  # complete sums over ~40 tokens
    assert torch.allclose(tf["values"], torch.tensor([g.value for g in batch], device=DEV), atol=TOL)


def _fake_rollout(pol, tok, n=6):
    prompts = [f"prompt number {i} " * (i + 1) for i in range(n)]
    gens = generate_batch(pol, tok, prompts, max_response_bytes=32,
                          generators=[torch.Generator().manual_seed(i) for i in range(n)])
    ro = Rollout(policy_version=0, gen_cfg={"temperature": 1.0})
    for i, g in enumerate(gens):
        ro.prompts.append(g.prompt_ids)
        ro.responses.append(g.response_ids)
        ro.logp_old.append(g.logp_sum)
        ro.values.append(g.value)
        ro.rewards.append(float(i % 3 == 0))
        end = i % 3 == 2
        ro.terminated.append(end)
        ro.episode_end.append(end)
    ro.next_values = ro.values[1:] + [0.0]
    return ro


@pytest.mark.parametrize("lam", [0.0, 0.03])
def test_ppo_update_r1_r3_share_start_and_ratio_loss_reaches_router(lam):
    """R1 (lambda 0) and R3 (lambda 0.03) start from identical weights and value heads; the
    ratio term must change the router update in R3."""
    tok = ByteTokenizer()
    base = ActorCritic(make(), value_init_seed=7).to(DEV)
    ro = _fake_rollout(base, tok)
    cfg = {"gamma": 0.99, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "ent_coef": 0.0, "epochs": 1,
           "minibatch": 3, "grad_clip": 1.0, "lambda_ratio": lam, "ratio_N": 4.0, "identity_tol": 100 * TOL}
    pol = copy.deepcopy(base)
    other = ActorCritic(make(), value_init_seed=7).to(DEV)
    assert all(torch.equal(a, b) for a, b in zip(pol.state_dict().values(), other.state_dict().values()))
    opt = torch.optim.AdamW(pol.parameters(), lr=1e-4)
    res = ppo_update(pol, opt, tok, ro, cfg, current_version=0, log=lambda *_: None)
    assert res["identity"]["max_abs_logp_diff"] < 100 * TOL
    assert all(s["finite"] for s in res["minibatches"]) and "bytes_per_chunk" in res["minibatches"][0]
    assert (res["minibatches"][0]["ratio_loss"] is None) == (lam == 0.0)
    dq = (pol.lm.routing_module.q_proj_layer.weight - base.lm.routing_module.q_proj_layer.weight).abs().sum()
    assert dq > 0  # the router is trained in both runs (never frozen)
    test_ppo_update_r1_r3_share_start_and_ratio_loss_reaches_router.dq = getattr(
        test_ppo_update_r1_r3_share_start_and_ratio_loss_reaches_router, "dq", {}) | {lam: float(dq)}


def test_ratio_term_changes_router_update():
    dq = getattr(test_ppo_update_r1_r3_share_start_and_ratio_loss_reaches_router, "dq", {})
    assert len(dq) == 2 and dq[0.0] != dq[0.03]
