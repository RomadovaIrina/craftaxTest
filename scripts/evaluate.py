"""Evaluate a student checkpoint in Craftax on a frozen manifest.

    python scripts/evaluate.py --ckpt runs/pretrain/hybrid_s0/best.pt --config configs/eval_final.json --out runs/eval/hybrid_s0_pre

Follow-up experiments choose the action at the action point with a rule (clat.rules), e.g.
    --set slot.rule=control      or      --set slot.rule=temperature slot.tau=0.5

Writes <out>/episodes.jsonl (every step: response text, parse status, action, reward, token/
byte/chunk counts) and <out>/summary.json. The final manifest must never be used for tuning;
use configs/eval_dev.json for every development decision."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import load_json  # noqa: E402
from clat.env import GOALS  # noqa: E402
from clat.evaluate import evaluate_policy, load_policy  # noqa: E402
from clat.rules import make_rule  # noqa: E402
from clat.runs import env_info, load_config, pick_device, write_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--goal", choices=GOALS, default=None, help="evaluate only this assigned goal")
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--slot-from", default=None, help="JSON file with a 'slot' entry (scripts/pick_setting.py) used as the rule")
ap.add_argument("--keep-slot", action="store_true", help="store the 43 action scores and the model state per step")
args = ap.parse_args()

cfg = load_config(args.config, args.set)
if args.slot_from:
    cfg["slot"] = json.loads(Path(args.slot_from).read_text(encoding="utf-8"))["slot"]
rule = make_rule(cfg.get("slot"))  # None = plain generation, as in every evaluation of the main comparison
rows = load_json(cfg["manifest"])
if cfg.get("core30_only"):
    rows = [r for r in rows if r.get("core30")]
if args.goal:
    rows = [r for r in rows if r["goal"] == args.goal]
    if not rows:
        ap.error(f"no {args.goal} episodes in {cfg['manifest']}")
rows = rows[: args.limit] if args.limit else rows
dev = pick_device(cfg.get("device", "auto"))
policy, tok, blob = load_policy(args.ckpt, dev)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
eps, summary = evaluate_policy(policy, tok, rows, cfg["protocol"], cfg["gen"], greedy=cfg.get("greedy", False),
                               batch_envs=cfg.get("batch_envs", 32), seed_offset=cfg.get("seed_offset", 0),
                               log=lambda r: print(json.dumps(r), flush=True), rule=rule, keep_slot=args.keep_slot)
with open(out / "episodes.jsonl", "w", encoding="utf-8") as f:
    for e in eps:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
lm = policy.lm if hasattr(policy, "lm") else policy
from clat.prompts import STUDENT_PROMPT_VERSION  # noqa: E402
summary.update(student_prompt_version=STUDENT_PROMPT_VERSION, ckpt=str(args.ckpt), arch=blob["arch"], manifest=cfg["manifest"], n_limit=args.limit,
               params=lm.param_report(), ckpt_counters=blob.get("counters"), env=env_info(),
               tokenizer={"kind": tok.kind, "vocab_size": tok.vocab_size})
if args.goal:
    summary["goal_filter"] = args.goal
write_json(out / "summary.json", summary)
print(json.dumps({k: summary[k] for k in ("n_episodes", "goal_sr_overall", "return_env_mean", "valid_output_rate",
                                           "tokens_out_mean", "decision_latency_s_mean", "wall_s")}, indent=1))
