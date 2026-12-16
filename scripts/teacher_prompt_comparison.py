"""Prepare and summarize paired Craftax teacher evaluations."""

import argparse
from collections import Counter
from pathlib import Path

from clat.data import EpisodeStore, load_json
from clat.env import GOALS
from clat.iron import GOAL, episode_facts, ticks_from_store_episode
from clat.metrics import paired_comparison
from clat.prompts import STUDENT_PROMPT_VERSION, load_teacher_template, sha, teacher_system_prompt
from clat.runs import write_json


VERSIONS = ("v4", "v5")
PREFIX = "balrog-style-craftax-adaptation-"
SEED_KEYS = ("goal", "map_seed", "env_seed", "gen_seed", "split")


def load_manifest(path):
    rows = load_json(path)
    if (Counter(r["goal"] for r in rows) != dict.fromkeys(GOALS, 20)
            or len({r["map_seed"] for r in rows}) != 100
            or len({r["episode_id"] for r in rows}) != 100
            or {r["split"] for r in rows} != {"final_eval"}):
        raise ValueError("expected the full 100-map final evaluation manifest")
    return rows


def prepare(root, manifest, source_meta, base_url):
    rows = load_manifest(manifest)
    meta = load_json(source_meta)
    if meta["teacher_prompt_version"] != PREFIX + "v4" or meta["student_prompt_version"] != STUDENT_PROMPT_VERSION:
        raise ValueError("expected original v4 teacher metadata with the current student observation format")
    root.mkdir(parents=True, exist_ok=True)
    fixed_manifest = root / "final_eval.json"
    if fixed_manifest.exists() and load_json(fixed_manifest) != rows:
        raise ValueError("this output directory is already tied to a different manifest")
    write_json(fixed_manifest, rows)

    teacher = {**meta["source"]["config"], "base_url": base_url}
    for version in VERSIONS:
        template = load_teacher_template(PREFIX + version)
        for goal, _ in GOALS.values():
            teacher_system_prompt(goal, template)
        config = {
            "manifest": str(fixed_manifest),
            "out_root": str(root / version),
            "teacher": teacher,
            "protocol": {**meta["protocol"], "prompt_version": PREFIX + version},
        }
        config_path = root / f"{version}.json"
        if config_path.exists() and load_json(config_path) != config:
            raise ValueError(f"{version} already has a different config in {root}")
        write_json(config_path, config)


def read_results(root, rows, version):
    cfg = load_json(root / f"{version}.json")
    store = EpisodeStore(root / version)
    template = load_teacher_template(PREFIX + version)
    goals = Counter()
    wins, iron = {}, {}
    for row in rows:
        episode_id = row["episode_id"]
        meta = load_json(store.dir(episode_id) / "meta.json")
        prompt = teacher_system_prompt(GOALS[row["goal"]][0], template)
        if (meta["status"] != "complete"
                or any(meta[k] != row[k] for k in SEED_KEYS)
                or meta["protocol"] != cfg["protocol"]
                or meta["student_prompt_version"] != STUDENT_PROMPT_VERSION
                or meta["source"]["config"] != cfg["teacher"]
                or meta["teacher_system_prompt_sha"] != sha(prompt)):
            raise ValueError(f"{version} episode {episode_id} differs from the planned protocol")
        wins[episode_id] = bool(meta["goal_reached"])
        goals[row["goal"]] += wins[episode_id]
        if row["goal"] == GOAL:
            episode = store.load_episode(episode_id)
            ticks = ticks_from_store_episode(episode)
            iron[episode_id] = episode_facts(ticks, wins[episode_id], meta["terminated_by"])
    counts = {
        "crafted": sum(f["crafted"] for f in iron.values()),
        "seen_after_craft": sum(bool(f["after"] and f["after"]["saw_iron"]) for f in iron.values()),
        "mined": sum(f["mined"] for f in iron.values()),
    }
    return {"by_goal": dict(goals), "success": wins, "iron": counts, "iron_episodes": iron}


def report(root):
    rows = load_manifest(root / "final_eval.json")
    results = {version: read_results(root, rows, version) for version in VERSIONS}
    v4, v5 = results["v4"], results["v5"]
    paired = paired_comparison(v4["success"], v5["success"])
    lines = [
        "# Teacher prompt comparison", "",
        "Qwen2.5-14B-Instruct-AWQ evaluated on the same 100 final maps per prompt.", "",
        "| Goal | v4 | v5 |", "|---|---:|---:|",
        *[f"| {goal} | {v4['by_goal'][goal]}/20 | {v5['by_goal'][goal]}/20 |" for goal in GOALS],
        f"| All goals | {sum(v4['success'].values())}/100 | {sum(v5['success'].values())}/100 |",
        "", f"v5 gained {paired['b_only']} goals and lost {paired['a_only']} on the paired maps.", "",
        "| Iron goal | Stone pickaxe | Saw ore after crafting | Mined iron |",
        "|---|---:|---:|---:|",
    ]
    for version, result in results.items():
        counts = result["iron"]
        lines.append(f"| {version} | {counts['crafted']}/20 | {counts['seen_after_craft']}/20 | {counts['mined']}/20 |")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(root / "report.json", {"variants": results, "paired": paired})
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("manifest", type=Path)
    prep.add_argument("source_meta", type=Path)
    prep.add_argument("base_url")
    stats = subs.add_parser("report")
    stats.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root.resolve(), args.manifest, args.source_meta, args.base_url)
    else:
        report(args.root.resolve())
