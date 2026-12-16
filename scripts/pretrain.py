"""Supervised pretraining of one student from scratch (resumable).

    python scripts/pretrain.py --config configs/pretrain_hybrid.json [--seed 1] [--set train.epochs=2] [--smoke]

Reads complete teacher episodes from ``data_root`` (split train / val), applies the shared
architecture-independent filter, fits the BPE on the training split only (gpt2), and writes
``runs/pretrain/<name>_s<seed>/``: config.json, env.json, params.json, data.json,
metrics.jsonl, last.pt, best.pt, milestone_*.pt."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore  # noqa: E402
from clat.models import ARCH_TOKENIZER, build_model  # noqa: E402
from clat.runs import JsonlLog, env_info, load_config, pick_device, write_json  # noqa: E402
from clat.sft import data_identity, encode_example, examples_from_episodes, train_sft  # noqa: E402
from clat.tokenization import BPETokenizer, ByteTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.epochs=2")
ap.add_argument("--smoke", action="store_true", help="tiny budget to verify the pipeline; not a result")
ap.add_argument("--no-resume", action="store_true")
args = ap.parse_args()

cfg = load_config(args.config, args.set)
if args.seed is not None:
    cfg["train"]["seed"] = args.seed
if args.smoke:
    cfg["train"].update(epochs=1, max_updates=4, eval_every=2, save_every=2)
    cfg["name"] += "_SMOKE"
arch, seed = cfg["arch"], cfg["train"]["seed"]
out = Path(cfg.get("out_root", "runs/pretrain")) / f"{cfg['name']}_s{seed}"
dev = pick_device(cfg.get("device", "auto"))

store = EpisodeStore(cfg["data_root"])
sources: dict[tuple, int] = {}  # (student prompt, teacher prompt, teacher id) -> episodes used


def tracked(episodes):
    for ep in episodes:
        m = ep["meta"]
        key = (m.get("student_prompt_version", "unrecorded"), m.get("teacher_prompt_version", "unrecorded"),
               (m.get("source") or {}).get("id", "unrecorded"))
        sources[key] = sources.get(key, 0) + 1
        yield ep


train_ex, removed_train = examples_from_episodes(tracked(store.iter_complete("train")), cfg["max_example_bytes"])
val_ex, removed_val = examples_from_episodes(tracked(store.iter_complete("val")), cfg["max_example_bytes"])
student_versions = sorted({k[0] for k in sources})
if len(student_versions) > 1:
    sys.exit(f"{cfg['data_root']} mixes student observation formats {student_versions}: one model cannot be "
             f"trained and then evaluated on both. Episodes per (student prompt, teacher prompt, teacher): {sources}")
if len(sources) > 1 and not cfg.get("allow_mixed_teacher", False):
    sys.exit(f"{cfg['data_root']} mixes teachers or teacher prompts: {sources}. Use a store with one source, or "
             "pass --set allow_mixed_teacher=true and state the mix in the report.")
if args.smoke:
    train_ex, val_ex = train_ex[:64], val_ex[:16]
if not train_ex:
    sys.exit(f"no training examples under {cfg['data_root']} (split 'train')")
if "synthetic" in Path(cfg["data_root"]).parts:
    print("WARNING: training on SYNTHETIC stub data - an implementation check, not a result")

if ARCH_TOKENIZER[arch] == "bpe":
    tok_path = out / "tokenizer.json"
    if tok_path.exists() and not args.no_resume:
        tok = BPETokenizer.load(tok_path)
    else:  # fitted on the training split only
        tok = BPETokenizer.train((e.prompt + "\n" + e.response for e in train_ex), vocab_size=cfg["bpe_vocab"])
        tok.save(tok_path)
else:
    tok = ByteTokenizer()

mcfg = dict(cfg["model"], vocab_size=tok.vocab_size)
torch.manual_seed(seed)
model = build_model(arch, mcfg).to(dev)
n_ctx = model.cfg.n_ctx
lens = [len(encode_example(tok, e)["ids"]) for e in train_ex + val_ex]
if max(lens) > n_ctx:
    sys.exit(f"{sum(l > n_ctx for l in lens)} examples exceed n_ctx={n_ctx} for {arch}; tighten the SHARED "
             "max_example_bytes rule (same exclusion for every architecture) instead of truncating")
params = model.param_report()
data = {"data_root": cfg["data_root"], "train_examples": len(train_ex), "val_examples": len(val_ex),
        "removed_train": removed_train, "removed_val": removed_val, "max_example_bytes": cfg["max_example_bytes"],
        "student_prompt_version": student_versions[0] if student_versions else None,
        "sources": [{"student_prompt": k[0], "teacher_prompt": k[1], "teacher": k[2], "episodes": n}
                    for k, n in sorted(sources.items())],
        "train_identity": data_identity(train_ex), "val_identity": data_identity(val_ex),
        "train_raw_bytes_per_epoch": sum(e.n_bytes for e in train_ex),
        "seq_len_min_max": [min(lens), max(lens)], "tokenizer": {"kind": tok.kind, "vocab_size": tok.vocab_size,
                                                                 "identity": tok.identity}}
write_json(out / "config.json", cfg)
write_json(out / "env.json", env_info())
write_json(out / "params.json", params)
write_json(out / "data.json", data)
print("params:", params)
print("data:", {k: v for k, v in data.items() if k != "tokenizer"})

res = train_sft(model, tok, train_ex, cfg["train"], val_ex, log=JsonlLog(out / "train_log.jsonl"), out_dir=out,
                arch=arch, resume=not args.no_resume,
                ckpt_extra={"student_prompt_version": data["student_prompt_version"]} if student_versions else None)
write_json(out / "summary.json", {"counters": res["counters"], "params_total": params["total"], "arch": arch,
                                  "seed": seed, "smoke": args.smoke, "final": res["history"][-1] if res["history"] else None})
print("done:", out, res["counters"])
