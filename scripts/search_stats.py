"""Search after crafting the stone pickaxe, per evaluation run (iron-goal episodes). CPU only, no model.

    python scripts/search_stats.py --eval runs/final/followup/fu_ctrl_large runs/final/followup/fu_front_stone_large \
        --out runs/final/followup/stats/search.md

Needs evaluations that recorded the position of every step (any run made after the follow-up code was
added). The distance to the nearest iron comes from a replay of the recorded actions."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.iron import GOAL, nearest_iron_at_craft, render_search, summarize_search  # noqa: E402
from clat.runs import read_jsonl, write_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--eval", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

sources = []
for d in args.eval:
    d = Path(d)
    protocol = json.loads((d / "summary.json").read_text(encoding="utf-8"))["protocol"]
    eps = [e for e in read_jsonl(d / "episodes.jsonl") if e["goal"] == GOAL]
    if eps and "pos" not in eps[0]["steps"][0]:
        print(f"{d.name}: positions were not recorded, left out", flush=True)
        continue
    sources.append((d.name, summarize_search([(e, nearest_iron_at_craft(e, protocol)) for e in eps])))
    print(f"{d.name}: {len(eps)} iron-goal episodes", flush=True)
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(render_search(sources), encoding="utf-8")
write_json(out.with_suffix(".json"), dict(sources))
print(render_search(sources))
