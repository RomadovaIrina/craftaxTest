"""How failed episodes ended, per goal, for evaluation folders written by scripts/evaluate.py. CPU only.

    python scripts/death_causes.py --eval runs/final/eval/gpt2_pre_best runs/final/eval/r2_post_last --out runs/final/stats/deaths.md

Evaluations made since vitals are recorded are read directly; older ones are replayed from their seeds and
recorded actions (an episode whose replay differs from the record is left out and counted). "A need at 0"
(food, drink or energy) and "hostile creature within 2 cells" describe the observation before the last
action: circumstances of the death, not a verdict on its cause. Episodes on the final maps are described
here; nothing in this table may be used to choose a setting or a checkpoint."""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import ReplayMismatch  # noqa: E402
from clat.runs import read_jsonl, write_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--eval", nargs="+", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()


def vitals_of(ep, protocol):
    """Per-step vitals (health, food, drink, energy, hostile_near) of one episode."""
    if ep["steps"] and "vitals" in ep["steps"][0]:
        return [s["vitals"] for s in ep["steps"]]
    from clat.iron import ticks_from_replay
    return [{"health": t.health, "food": t.food, "drink": t.drink, "energy": t.energy, "hostile_near": t.hostile_near}
            for t in ticks_from_replay(ep, protocol)]


def med(xs):
    return statistics.median(xs) if xs else None


def n(x):
    return "-" if x is None else f"{x:g}"


rows, numbers = [], {}
for folder in map(Path, args.eval):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    eps = read_jsonl(folder / "episodes.jsonl")
    skipped, cells = 0, {}
    for goal in list(dict.fromkeys(e["goal"] for e in eps)) + ["all"]:
        sub = [e for e in eps if goal == "all" or e["goal"] == goal]
        bad = [e for e in sub if not e["goal_reached"]]
        died = [e for e in bad if e.get("terminated_by") == "env"]
        facts = []
        for e in died:
            if goal == "all":
                facts.append(e["_facts"]) if "_facts" in e else None
                continue
            try:
                v = vitals_of(e, summary["protocol"])
            except ReplayMismatch:
                skipped += 1
                continue
            first = lambda k: next((i for i, x in enumerate(v) if x[k] == 0), None)  # noqa: E731
            end = v[-1]
            e["_facts"] = {"need_zero": min(end["food"], end["drink"], end["energy"]) == 0, "hostile_near": bool(end["hostile_near"]),
                           "drink_zero_step": first("drink"), "food_zero_step": first("food"), "energy_zero_step": first("energy")}
            facts.append(e["_facts"])
        cells[goal] = {"episodes": len(sub), "failed": len(bad), "died": len(died), "step_limit": sum(bool(e.get("truncated")) for e in bad),
                       "described": len(facts),
                       "need_zero_only": sum(f["need_zero"] and not f["hostile_near"] for f in facts),
                       "hostile_only": sum(f["hostile_near"] and not f["need_zero"] for f in facts),
                       "both": sum(f["need_zero"] and f["hostile_near"] for f in facts),
                       "neither": sum(not f["need_zero"] and not f["hostile_near"] for f in facts),
                       "death_step_median": med([e["n_steps"] for e in died]),
                       "success_step_median": med([e["n_steps"] for e in sub if e["goal_reached"]]),
                       "drink_zero_step_median": med([f["drink_zero_step"] for f in facts if f["drink_zero_step"] is not None])}
        c = cells[goal]
        rows.append(f"| {folder.name} | {goal} | {c['episodes']} | {c['failed']} | {c['died']} | {c['step_limit']} | {c['need_zero_only']} | "
                    f"{c['both']} | {c['hostile_only']} | {c['neither']} | {n(c['death_step_median'])} | {n(c['success_step_median'])} |")
    numbers[folder.name] = {"manifest": summary.get("manifest"), "replay_mismatches": skipped, "goals": cells}
    print(f"{folder.name}: {cells['all']['died']} deaths in {cells['all']['episodes']} episodes, {skipped} not replayable", flush=True)

text = "\n".join([
    "# How failed episodes ended", "",
    "Per goal. \"A need at 0\": food, drink or energy was 0 in the observation before the last action. \"Hostile near\": a zombie "
    "or skeleton within 2 cells in that observation. These are circumstances of the death, not a verdict on its cause. "
    "Description only: nothing here may be used to choose a setting or a checkpoint on the final maps.", "",
    "| Run | Goal | Episodes | Failed | Died | Step limit | Died: need at 0 only | need at 0 and hostile near | hostile near only | neither | "
    "Median step of death | Median step of success |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|", *rows, ""])
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(text, encoding="utf-8")
write_json(out.with_suffix(".json"), numbers)
print(text)
