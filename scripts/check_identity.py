"""Reproduce the rollout/update likelihood mismatch without the environment.

A rollout scores response token j from a forward over the prefix (prompt + first j tokens), in a batch
with other rows of other lengths. The PPO update scores the whole response in one forward. For a causal
model both must agree. This script measures the agreement on recorded examples and, for models with a
router, counts chunk boundaries that differ between the two forwards at the same positions.

    python scripts/check_identity.py --ckpt runs/overnight/pretrain/hybrid_s0/best.pt --store data/teacher/dataset \
        --out runs/diagnostics/identity_hybrid_sft.json
"""
import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore  # noqa: E402
from clat.evaluate import load_policy  # noqa: E402
from clat.ppo import pad_batch  # noqa: E402
from clat.runs import pick_device, write_json  # noqa: E402
from clat.sft import encode_example, examples_from_episodes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--store", required=True)
ap.add_argument("--n", type=int, default=256, help="examples (validation split)")
ap.add_argument("--cuts", type=int, default=6, help="prefix lengths tested per example")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--out", required=True)
args = ap.parse_args()

dev = pick_device("auto")
model, tok, blob = load_policy(args.ckpt, dev)
ex, _ = examples_from_episodes(EpisodeStore(args.store).iter_complete("val"), 3000)
rng = random.Random(0)
rng.shuffle(ex)
enc = [encode_example(tok, e) for e in ex[: args.n]]


@torch.no_grad()
def forward(seqs):
    ids, attn = pad_batch(seqs, tok.pad_id)
    out = model(ids.to(dev), attn.to(dev))
    lp = torch.log_softmax(out["logits"].float(), -1)
    router = out["aux"].get("router")
    bm, bp = (router[0][0].bool().cpu(), router[0][1].float().cpu()) if router else (None, None)
    return lp.cpu(), bm, bp


rows = []
for i in range(0, len(enc), args.batch):
    group = enc[i:i + args.batch]
    full_lp, full_bm, full_bp = forward([e["ids"] for e in group])
    cuts = [sorted(rng.sample(range(e["n_prompt"], len(e["ids"])), min(args.cuts, len(e["ids"]) - e["n_prompt"]))) for e in group]
    for c in range(args.cuts):
        sel = [(k, cuts[k][c]) for k in range(len(group)) if c < len(cuts[k])]
        if not sel:
            continue
        pre_lp, pre_bm, pre_bp = forward([group[k]["ids"][:L] for k, L in sel])  # predicts token at position L
        for j, (k, L) in enumerate(sel):
            tgt = group[k]["ids"][L]
            d = abs(float(pre_lp[j, L - 1, tgt]) - float(full_lp[k, L - 1, tgt]))
            rec = {"len": L, "abs_logp_diff": d}
            if full_bm is not None:
                flip = pre_bm[j, :L] != full_bm[k, :L]
                rec["boundary_flips"] = int(flip.sum())
                rec["chunks_prefix"], rec["chunks_full"] = int(pre_bm[j, :L].sum()), int(full_bm[k, :L].sum())
                if rec["boundary_flips"]:
                    rec["flip_prob_margin"] = float((full_bp[k, :L][flip] - 0.5).abs().max())
                rec["max_abs_boundary_prob_diff"] = float((pre_bp[j, :L] - full_bp[k, :L]).abs().max())
            rows.append(rec)

d = torch.tensor([r["abs_logp_diff"] for r in rows])
res = {"ckpt": args.ckpt, "arch": blob["arch"], "comparisons": len(rows), "token_abs_logp_diff": {
    "mean": float(d.mean()), "p99": float(d.quantile(0.99)), "max": float(d.max())}}
if rows and "boundary_flips" in rows[0]:
    fl = [r for r in rows if r["boundary_flips"]]
    nf = [r for r in rows if not r["boundary_flips"]]
    res.update(comparisons_with_boundary_flip=len(fl), flipped_positions=sum(r["boundary_flips"] for r in fl),
               logp_diff_when_flip={"mean": sum(r["abs_logp_diff"] for r in fl) / max(1, len(fl)),
                                    "max": max((r["abs_logp_diff"] for r in fl), default=None)},
               logp_diff_when_no_flip={"mean": sum(r["abs_logp_diff"] for r in nf) / max(1, len(nf)),
                                       "max": max((r["abs_logp_diff"] for r in nf), default=None)},
               max_prob_margin_at_flips=max((r["flip_prob_margin"] for r in fl), default=None),
               max_abs_boundary_prob_diff=max(r["max_abs_boundary_prob_diff"] for r in rows),
               worst=sorted(rows, key=lambda r: -r["abs_logp_diff"])[:5])
write_json(args.out, res)
print(res)
