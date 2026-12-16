"""Verify and compare the fixed iron development episodes by replaying the recorded actions."""
import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import load_json  # noqa: E402
from clat.iron import GOAL, episode_facts, funnel_summary, iron_dev_rows, ticks_from_replay  # noqa: E402
from clat.runs import read_jsonl, write_json  # noqa: E402

MANIFEST = "manifests/dev_large.json"
ARMS = {
    "control": "43-action control",
    "iron_subgoal": "Subgoal",
    "iron_subgoal_search": "Subgoal + remembered ore / frontier",
}
PROTOCOL_KEYS = ("manifest", "arch", "student_prompt_version", "ckpt_counters",
                 "protocol", "gen_cfg", "greedy", "seed_offset", "batch_envs")


def signature(row):
    return tuple(row[k] for k in ("episode_id", "map_seed", "env_seed", "gen_seed"))


def load_arm(folder, arm, expected, baseline):
    summary = load_json(folder / "summary.json")
    if summary["slot"]["rule"] != arm:
        raise ValueError(f"{folder} was not run with the {arm} rule")
    if any(summary[k] != baseline[k] for k in PROTOCOL_KEYS):
        raise ValueError(f"{folder} differs from the control checkpoint or evaluation protocol")
    iron_only = baseline.get("goal_filter") == GOAL
    if iron_only and summary["ckpt"] != baseline["ckpt"]:
        raise ValueError(f"{folder} differs from the control checkpoint")
    if (arm != "control" or iron_only) and (summary.get("goal_filter") != GOAL
                                             or summary["n_episodes"] != len(expected)):
        raise ValueError(f"{folder} is not a full iron-only evaluation")
    rows = [e for e in read_jsonl(folder / "episodes.jsonl") if e["goal"] == GOAL]
    if len(rows) != len(expected) or {signature(e) for e in rows} != expected:
        raise ValueError(f"{folder} does not contain exactly the 60 paired iron episodes")
    return summary, rows


def paired_mining(before, after):
    """Success changes and step deltas on the same maps."""
    earlier = {eid for eid, facts in before.items() if facts["mined"]}
    later = {eid for eid, facts in after.items() if facts["mined"]}
    both = earlier & later
    deltas = [after[eid]["n_steps"] - before[eid]["n_steps"] for eid in both]
    return {"gained": len(later - earlier), "lost": len(earlier - later), "both_mined": len(both),
            "median_step_delta": statistics.median(deltas) if deltas else None}


def report(folders, out):
    baseline = load_json(folders[0] / "summary.json")
    if baseline["manifest"] != MANIFEST:
        raise ValueError("the control must use the large development manifest")
    if baseline.get("goal_filter") != GOAL and baseline["arch"] != "gpt2":
        raise ValueError("a full-manifest control is supported only for the original GPT-2 run")
    expected = {signature(row) for row in iron_dev_rows(load_json(MANIFEST))}
    runs = [load_arm(folder, arm, expected, baseline) for folder, arm in zip(folders, ARMS)]
    results = {}
    lines = [
        "# Iron-goal funnel", "",
        "Every arm uses the same 60 development maps, environment seeds and generation seeds.",
        "The second column counts episodes with the stone-pickaxe achievement.",
        "The third counts episodes with a lit iron cell visible after crafting.",
        "The fourth counts episodes that unlocked the iron achievement.", "",
        "| Variant | Crafted a stone pickaxe | Saw iron after crafting | Mined iron | "
        "Median steps to craft | Median steps craft to sight | Median steps sight to mine |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (arm, label), (summary, rows) in zip(ARMS.items(), runs):
        facts = {}
        for e in rows:
            ticks = ticks_from_replay(e, summary["protocol"])
            facts[e["episode_id"]] = episode_facts(ticks, e["goal_reached"], e["terminated_by"])
        counts = funnel_summary(list(facts.values()))
        cells = [f'{counts[k]}/{counts["episodes"]}' for k in ("crafted", "seen_after_craft", "mined")]
        for name in ("median_steps_to_craft", "median_steps_craft_to_sight", "median_steps_sight_to_mine"):
            cells.append(str(counts[name]) if counts[name] is not None else "–")
        lines.append("| " + " | ".join([label, *cells]) + " |")
        results[arm] = {"funnel": counts, "episodes": facts}
    pairs = [
        ("control", "iron_subgoal"),
        ("control", "iron_subgoal_search"),
        ("iron_subgoal", "iron_subgoal_search"),
    ]
    lines += ["", "## Paired mining results", "",
              "Steps compare only maps with iron mined by both variants. A negative delta means fewer steps.", "",
              "| Comparison | Gained | Lost | Both mined | Median step delta |",
              "|---|---:|---:|---:|---:|"]
    comparisons = []
    for before, after in pairs:
        paired = paired_mining(results[before]["episodes"], results[after]["episodes"])
        comparisons.append({"before": before, "after": after, **paired})
        delta = paired["median_step_delta"]
        lines.append(f"| {ARMS[before]} → {ARMS[after]} | {paired['gained']} | {paired['lost']} | "
                     f"{paired['both_mined']} | {delta if delta is not None else '–'} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    write_json(out.with_suffix(".json"), {"manifest": MANIFEST, "arch": baseline["arch"],
                                         "checkpoint": baseline["ckpt"], "arms": results, "paired": comparisons})
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--subgoal", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report((args.control, args.subgoal, args.search), args.out)
