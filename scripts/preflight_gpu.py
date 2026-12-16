"""GPU server preflight. Run after scripts/setup_server.sh, before any long run:

    .venv/bin/python scripts/preflight_gpu.py [--quick] [--skip-pytest]

Every check does real work at the intended model sizes (forward, backward, generation) and is
recorded as pass / FAIL with numbers in runs/preflight/gpu_preflight.json and
docs/server_preflight.md. A working GPU alone does not establish that the Mamba2 / Triton /
FlashAttention / causal-conv1d kernels work; these checks do."""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clat.generate import generate_batch  # noqa: E402
from clat.models import ActorCritic, build_model, hnet_official  # noqa: E402
from clat.ppo import pad_batch, sequence_logprobs  # noqa: E402
from clat.runs import env_info, load_config, write_json  # noqa: E402
from clat.sft import Example, collate, encode_example, response_loss  # noqa: E402
from clat.tokenization import ByteTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="skip throughput benchmarks")
ap.add_argument("--skip-pytest", action="store_true")
args = ap.parse_args()

R = {"env": env_info(), "checks": {}}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = ByteTokenizer()


def check(name):
    def deco(fn):
        t0 = time.time()
        try:
            out = fn() or {}
            R["checks"][name] = {"status": "pass", **out}
        except Exception as e:  # recorded, never hidden
            R["checks"][name] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}",
                                 "trace": traceback.format_exc()[-1500:]}
        R["checks"][name]["seconds"] = round(time.time() - t0, 2)
        print(f"[{R['checks'][name]['status']:4}] {name}: "
              f"{ {k: v for k, v in R['checks'][name].items() if k not in ('status', 'trace')} }", flush=True)
        return fn
    return deco


def sample_examples(n=8, prompt_bytes=1300, resp_bytes=260):
    """Real stub prompts when a synthetic store exists, otherwise ASCII filler of realistic length."""
    store = ROOT / "data" / "synthetic" / "stub_dataset" / "episodes"
    ex = []
    if store.exists():
        from clat.data import EpisodeStore
        from clat.sft import examples_from_episodes
        ex = examples_from_episodes(list(EpisodeStore(store.parent).iter_complete())[:10])[0][:n]
    while len(ex) < n:
        i = len(ex)
        ex.append(Example(("map row .T~S@ " * 200)[: prompt_bytes + 17 * i],
                          "<reasoning>" + ("I move toward the tree. " * 20)[: resp_bytes - 40] + "</reasoning>\n<action>DO</action>",
                          "filler", i))
    return ex


def perturb_router(m):
    r = (m.lm if hasattr(m, "lm") else m)
    r = r.routing_module if hasattr(r, "routing_module") else r.model.backbone.routing_module
    with torch.no_grad():
        r.q_proj_layer.weight.add_(0.3 * torch.randn_like(r.q_proj_layer.weight))


@check("cuda_available")
def _():
    assert torch.cuda.is_available(), "no CUDA device"
    return {"gpu": R["env"].get("gpu"), "vram_gb": R["env"].get("vram_gb")}


@check("official_stack_imports")
def _():
    import causal_conv1d  # noqa: F401
    import flash_attn  # noqa: F401
    import mamba_ssm  # noqa: F401
    import triton  # noqa: F401
    hnet_official.official_full()
    assert hnet_official.BACKEND == "official"
    return {"backend": hnet_official.BACKEND}


@check("dechunk_ema_kernel_vs_reference_fp32")
def _():
    dc = hnet_official.official_dc()
    torch.manual_seed(0)
    B, L, D = 3, 700, 256
    layer = dc.DeChunkLayer(D, dtype=torch.float32).to(dev)
    bmask = torch.rand(B, L, device=dev) < 0.3
    bmask[:, 0] = True
    p = torch.rand(B, L, device=dev)
    prob = torch.stack((1 - p, p), -1)
    M = int(bmask.sum(-1).max())
    z = torch.randn(B, M, D, device=dev)
    out = layer(z, bmask, prob, mask=torch.ones(B, L, dtype=torch.bool, device=dev))
    # plain EMA over each row's chunks
    worst = 0.0
    for b in range(B):
        pb = p[b][bmask[b]].clamp(1e-4, 1 - 1e-4).double()
        prev, ref = torch.zeros(D, dtype=torch.float64, device=dev), []
        for k in range(len(pb)):
            prev = pb[k] * z[b, k].double() + (1 - pb[k]) * prev
            ref.append(prev)
        ref = torch.stack(ref)[bmask[b].cumsum(0) - 1]
        worst = max(worst, float((out[b].double() - ref).abs().max()))
    assert torch.isfinite(out).all() and worst < 1e-3, worst
    return {"max_abs_diff": worst}


MODELS = {}
for arch in ("gpt2", "hybrid", "hnet"):
    @check(f"build_{arch}")
    def _(arch=arch):
        cfg = load_config(ROOT / "configs" / f"pretrain_{arch}.json")
        torch.manual_seed(0)
        m = build_model(arch, dict(cfg["model"], vocab_size=4096 if arch == "gpt2" else tok.vocab_size)).to(dev)
        MODELS[arch] = m
        return {"params": m.param_report()}


@check("param_match_within_10pct")
def _():
    assert set(MODELS) == {"gpt2", "hybrid", "hnet"}, f"only built: {sorted(MODELS)}"
    base = MODELS["gpt2"].param_report()["total"]
    out = {a: MODELS[a].param_report()["total"] for a in MODELS}
    out["ratio_to_gpt2"] = {a: round(out[a] / base, 3) for a in MODELS}
    assert all(abs(v - 1) <= 0.10 for v in out["ratio_to_gpt2"].values()), out
    return out


for arch in ("hybrid", "hnet"):
    tol = 2e-3 if arch == "hybrid" else 0.5  # hnet runs in bf16: report, expect coarse agreement

    @check(f"{arch}_forward_backward_router_grads")
    def _(arch=arch):
        m = MODELS[arch].train()
        ex = sample_examples(4)
        b = collate([encode_example(tok, e) for e in ex], tok.pad_id)
        loss, st = response_loss(m, b, {"alpha": 0.03, "N": 4.0})
        m.zero_grad()
        loss.backward()
        gr = [p.grad for n, p in m.named_parameters() if "routing_module" in n]
        assert torch.isfinite(loss) and all(g is not None and torch.isfinite(g).all() for g in gr)
        gsum = float(sum(g.abs().sum() for g in gr))
        assert gsum > 0, "router received no gradient"
        allg = [p.grad for p in m.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in allg)
        return {"loss": float(loss), "router_grad_abs_sum": gsum, "seq_len": int(b["ids"].shape[1]),
                "boundary_rate_at_init": st["chunks_prompt"] / max(1, st["prompt_bytes"]),
                "bytes_per_chunk_at_init": (st["prompt_bytes"] + st["resp_bytes"]) / max(1, st["chunks_prompt"] + st["chunks_resp"]),
                "ratio_loss": st.get("ratio_loss_sum", 0) / max(1, st.get("ratio_n", 1))}

    @check(f"{arch}_causality_and_padding")
    def _(arch=arch, tol=tol):
        import copy
        m = copy.deepcopy(MODELS[arch]).eval()
        perturb_router(m)
        torch.manual_seed(1)
        a = torch.randint(32, 127, (1, 900), device=dev)
        b2 = a.clone()
        b2[0, 600:] = torch.randint(32, 127, (300,), device=dev)
        with torch.no_grad():
            oa, ob = m(a), m(b2)
            causal = float((oa["logits"][0, :600] - ob["logits"][0, :600]).abs().max())
            ids, attn = pad_batch([a[0, :500].tolist(), a[0].tolist()], tok.pad_id)
            both = m(ids.to(dev), attn.to(dev))
            alone = m(a[:, :500])
            pad = float((both["logits"][0, :500] - alone["logits"][0]).abs().max())
        assert causal < tol and pad < tol, (causal, pad)
        return {"prefix_logit_max_diff": causal, "padding_logit_max_diff": pad, "tolerance": tol,
                "chunks": int(oa["aux"]["n_chunks"][0])}

    @check(f"{arch}_generation_and_ppo_identity")
    def _(arch=arch, tol=tol):
        import copy
        pol = ActorCritic(copy.deepcopy(MODELS[arch]), value_init_seed=0).to(dev).eval()
        perturb_router(pol)
        prompts = [e.prompt for e in sample_examples(6)]
        t0 = time.time()
        gens = generate_batch(pol, tok, prompts, max_response_bytes=96,
                              generators=[torch.Generator().manual_seed(i) for i in range(6)])
        dt = time.time() - t0
        with torch.no_grad():
            tf = sequence_logprobs(pol, tok.pad_id, [g.prompt_ids for g in gens], [g.response_ids for g in gens])
        d = float((tf["logp"].cpu() - torch.tensor([g.logp_sum for g in gens])).abs().max())
        dv = float((tf["values"].cpu() - torch.tensor([g.value for g in gens])).abs().max())
        text = gens[0].text
        text.encode("utf-8")
        assert d < 50 * tol, f"summed log-prob mismatch {d}"
        return {"max_abs_summed_logp_diff": d, "max_abs_value_diff": dv, "tolerance": 50 * tol,
                "tokens": sum(len(g.response_ids) for g in gens), "seconds": round(dt, 2),
                "stop_reasons": [g.stop_reason for g in gens]}

if not args.quick:
    for arch in ("gpt2", "hybrid", "hnet"):
        @check(f"throughput_sft_{arch}")
        def _(arch=arch):
            from clat.tokenization import BPETokenizer
            m = MODELS[arch].train()
            ex = sample_examples(32, prompt_bytes=2200, resp_bytes=600)
            t = tok if arch != "gpt2" else BPETokenizer.train([e.prompt + e.response for e in ex], vocab_size=4096)
            if arch == "gpt2":  # ids must stay inside the 4096-entry embedding
                assert t.vocab_size <= 4096
            enc = [encode_example(t, e) for e in ex]
            opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
            out = {}
            for mb in (8, 16, 32):
                try:
                    torch.cuda.reset_peak_memory_stats()
                    b = collate(enc[:mb], t.pad_id)
                    for i in range(3):
                        if i == 1:
                            torch.cuda.synchronize()
                            t0 = time.time()
                        loss, _ = response_loss(m, b, {"alpha": 0.03, "N": 4.0} if arch != "gpt2" else None)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    torch.cuda.synchronize()
                    out[f"mb{mb}"] = {"s_per_step": round((time.time() - t0) / 2, 4), "seq_len": int(b["ids"].shape[1]),
                                      "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20)}
                except torch.OutOfMemoryError:
                    out[f"mb{mb}"] = "OOM"
                    torch.cuda.empty_cache()
            return out

        @check(f"throughput_generation_{arch}")
        def _(arch=arch):
            if arch == "gpt2":
                return {"skipped": "needs a fitted BPE; measured by the first evaluation run"}
            pol = ActorCritic(MODELS[arch]).to(dev).eval()
            prompts = [e.prompt for e in sample_examples(32)]
            torch.cuda.synchronize()
            t0 = time.time()
            gens = generate_batch(pol, tok, prompts, max_response_bytes=64,
                                  generators=[torch.Generator().manual_seed(i) for i in range(32)])
            torch.cuda.synchronize()
            dt = time.time() - t0
            n = sum(len(g.response_ids) for g in gens)
            return {"batch": 32, "new_bytes_per_row": 64, "seconds": round(dt, 2),
                    "s_per_decision_at_64_bytes": round(dt / 32, 4),
                    "projected_s_per_decision_at_300_bytes": round(dt / 32 * 300 / 64, 3), "tokens": n}

if not args.skip_pytest:
    @check("pytest_with_official_stack")
    def _():
        env = dict(os.environ, CLAT_OUTER="mamba2")
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x"], cwd=ROOT, env=env, capture_output=True, text=True)
        tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:]
        assert p.returncode == 0, p.stdout[-1500:]
        return {"result": tail}

R["failed"] = [k for k, v in R["checks"].items() if v["status"] != "pass"]
write_json(ROOT / "runs" / "preflight" / "gpu_preflight.json", R)
lines = ["# Server preflight (generated by scripts/preflight_gpu.py)", "",
         f"Date: {R['env']['time']}  ", f"GPU: {R['env'].get('gpu')} ({R['env'].get('vram_gb')} GB), CUDA {R['env'].get('cuda')}, "
         f"torch {R['env']['torch']}, mamba_ssm {R['env'].get('mamba_ssm')}, flash_attn {R['env'].get('flash_attn')}", "",
         "| Check | Status | Details |", "|---|---|---|"]
for k, v in R["checks"].items():
    det = {a: b for a, b in v.items() if a not in ("status", "trace", "seconds")}
    lines.append(f"| {k} | {v['status']} | `{json.dumps(det, default=str)[:400]}` |")
(ROOT / "docs" / "server_preflight.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\nFAILED:" if R["failed"] else "\nALL CHECKS PASSED", R["failed"] or "")
sys.exit(1 if R["failed"] else 0)
