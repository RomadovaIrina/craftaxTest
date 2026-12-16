"""Implementation check: a randomly initialised GPT-2 baseline (4 layers, width 256) must
memorise a few dozen SYNTHETIC stub examples on CPU. This is NOT a trained Craftax baseline:
the data come from a scripted stub, not a teacher, and the result says nothing about play.

    python scripts/overfit_gpt2_cpu.py --store data/synthetic/stub_dev --n 48 --out runs/overfit_gpt2_cpu
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore  # noqa: E402
from clat.generate import generate  # noqa: E402
from clat.models import GPT2, GPT2Config  # noqa: E402
from clat.sft import evaluate, examples_from_episodes, save_checkpoint, train_sft  # noqa: E402
from clat.tokenization import BPETokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--store", default="data/synthetic/stub_dev")
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--out", default="runs/overfit_gpt2_cpu")
args = ap.parse_args()
torch.set_num_threads(max(1, torch.get_num_threads()))

episodes = list(EpisodeStore(args.store).iter_complete())
all_ex, removed = examples_from_episodes(episodes)
# distinct (prompt, response) pairs only, so memorisation is well defined
uniq = list({(e.prompt, e.response): e for e in all_ex}.values())
random.Random(0).shuffle(uniq)
train = uniq[: args.n]
tok = BPETokenizer.train([e.prompt + "\n" + e.response for e in uniq], vocab_size=4096)
out = Path(args.out)
tok.save(out / "tokenizer.json")
cfg_m = GPT2Config(vocab_size=tok.vocab_size)
torch.manual_seed(0)
model = GPT2(cfg_m)
lens = [len(tok.encode(e.prompt)) + len(tok.encode(e.response)) + 3 for e in train]
print(f"episodes={len(episodes)} examples={len(all_ex)} removed={removed} unique={len(uniq)} train={len(train)}")
print(f"tokenizer vocab={tok.vocab_size}  example tokens min/max={min(lens)}/{max(lens)}  params={model.param_report()}")

before = evaluate(model, tok, train)
cfg = {"lr": 1e-3, "betas": [0.9, 0.95], "weight_decay": 0.0, "grad_clip": 1.0, "warmup_frac": 0.05,
       "epochs": args.epochs, "batch_examples": 16, "micro_batch": 8, "seed": 0}
t0 = time.time()
res = train_sft(model, tok, train, cfg, log=lambda r: print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                                         for k, v in r.items()}))
                if r["update"] % 10 == 0 else None)
train_s = time.time() - t0
after = evaluate(model, tok, train)

model.eval()
gen = []
for e in train[:16]:
    g = generate(model, tok, e.prompt, greedy=True, max_response_bytes=1024)
    gen.append({"exact": g.text == e.response, "stop": g.stop_reason, "target": e.response, "generated": g.text})
exact = sum(x["exact"] for x in gen) / len(gen)
metrics = {"note": "SYNTHETIC stub data; implementation overfit check only, not a Craftax baseline",
           "n_train": len(train), "removed": removed, "tokenizer_vocab": tok.vocab_size,
           "params": model.param_report(), "before": before, "after": after, "train_seconds": train_s,
           "counters": res["counters"], "greedy_exact_match_16": exact,
           "first_loss": res["history"][0]["loss"], "last_loss": res["history"][-1]["loss"],
           "examples": gen[:3]}
(out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
save_checkpoint(out / "ckpt.pt", model, tok, "gpt2", res.get("optimizer"), res.get("scheduler"), res["counters"], cfg)
print(json.dumps({k: metrics[k] for k in ("before", "after", "first_loss", "last_loss", "greedy_exact_match_16",
                                           "train_seconds")}, indent=1))
