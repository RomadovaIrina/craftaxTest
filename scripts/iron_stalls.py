"""Where are iron-goal episodes lost, for the teacher and for evaluated students? CPU only, no model.

    python scripts/iron_stalls.py --store data/teacher/dataset \
        --eval runs/final/eval/gpt2_pre_best runs/final/eval/hybrid_pre_best \
        --out runs/final/stats/iron_stalls.md

Teacher episodes are read from the store (observations are recorded). Each --eval folder is the output
of scripts/evaluate.py: its iron-goal episodes are replayed from their seeds and recorded actions, and an
episode whose replay differs from the record is left out and listed. Writes the Markdown report and a
JSON file of the same name with the numbers and the per-episode facts. Student folders hold episodes on
the final maps: the output is description only, never a basis for choosing a setting or a checkpoint."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore, ReplayMismatch, load_json  # noqa: E402
from clat.iron import (  # noqa: E402
    GOAL, REFERENCE_GOAL, craft_step, episode_facts, render, summarize, summarize_reference, ticks_from_replay,
    ticks_from_store_episode,
)

ap = argparse.ArgumentParser()
ap.add_argument("--store", default=None, help="teacher episode store")
ap.add_argument("--eval", nargs="*", default=[], help="evaluation output folders (episodes.jsonl + summary.json)")
ap.add_argument("--out", default="runs/diagnostics/iron_stalls.md")
ap.add_argument("--dev-maps", action="store_true", help="the --eval folders hold development-map episodes (changes the note in the report)")
args = ap.parse_args()
if not args.store and not args.eval:
    sys.exit("nothing to analyse: give --store and/or --eval")
sources, details = [], {}


def add(name, facts, reference, excluded):
    """facts: [(episode_id, facts dict)]"""
    sources.append({"name": name, "iron": summarize([f for _, f in facts]),
                    "reference": summarize_reference(reference), "excluded": excluded})
    details[name] = [{"episode_id": eid, **f} for eid, f in facts]
    print(f"{name}: {len(facts)} iron-goal episodes, {len(reference)} {REFERENCE_GOAL} episodes, {len(excluded)} left out",
          flush=True)


if args.store:
    store = EpisodeStore(args.store)
    by_split = {}  # split -> (facts, reference)
    for d in sorted((store.root / "episodes").iterdir()):
        if not (d / "meta.json").exists():
            continue
        meta = load_json(d / "meta.json")
        if meta.get("status") != "complete" or meta["goal"] not in (GOAL, REFERENCE_GOAL):
            continue
        ep = store.load_episode(d.name)
        facts, reference = by_split.setdefault(meta.get("split"), ([], []))
        if meta["goal"] == GOAL:
            ended = meta.get("terminated_by") or "truncated"
            facts.append((meta["episode_id"], episode_facts(ticks_from_store_episode(ep), meta["goal_reached"], ended)))
        else:
            reference.append({"t_craft": craft_step([s["new_achievements"] for s in ep["steps"]]), "n_steps": len(ep["steps"])})
    add("Teacher, all episodes", [f for v in by_split.values() for f in v[0]], [r for v in by_split.values() for r in v[1]], [])
    if "train" in by_split:
        add("Teacher, training split", *by_split["train"], [])

for folder in args.eval:
    folder = Path(folder)
    summary = load_json(folder / "summary.json")
    protocol = summary["protocol"]
    facts, reference, excluded = [], [], []
    with open(folder / "episodes.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep["goal"] == REFERENCE_GOAL:
                reference.append({"t_craft": craft_step([s["new_achievements"] for s in ep["steps"]]), "n_steps": ep["n_steps"]})
            if ep["goal"] != GOAL:
                continue
            try:
                ticks = ticks_from_replay(ep, protocol)
            except ReplayMismatch as e:
                excluded.append(str(e))
                continue
            facts.append((ep["episode_id"], episode_facts(ticks, ep["goal_reached"], ep.get("terminated_by") or "truncated")))
    add(f"{folder.name} ({summary.get('manifest', 'unknown manifest')})", facts, reference, excluded)

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
text = render(sources, student_maps="development" if args.dev_maps else "final")
out.write_text(text, encoding="utf-8")
out.with_suffix(".json").write_text(json.dumps({"sources": sources, "episodes": details}, indent=1), encoding="utf-8")
print(text)
