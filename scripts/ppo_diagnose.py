"""Summarise a PPO training log (see clat.ppo_diag). Reads only the log; no environment, no GPU.

    python scripts/ppo_diagnose.py --log runs/ppo_v2/r2_gpt2_ppo_v2_s0/log.jsonl --out runs/stats/ppo_v2_r2.md"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.ppo_diag import diagnose, render  # noqa: E402
from clat.runs import read_jsonl, write_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--out", required=True, help="Markdown file; a .json with the same numbers is written next to it")
ap.add_argument("--name", default=None)
ap.add_argument("--window", type=int, default=3, help="iterations pooled at each end")
args = ap.parse_args()

recs = read_jsonl(args.log)
d = diagnose(recs, args.window)
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
text = render(args.name or Path(args.log).parent.name, d, recs)
out.write_text(text, encoding="utf-8")
write_json(out.with_suffix(".json"), d)
print(text.split("## Every iteration")[0])
