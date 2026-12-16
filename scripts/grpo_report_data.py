"""Rebuild paired GRPO evidence from the downloaded archives. No policy inference."""
from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/cleanrl_comparison"
NEW = BASE / "grpo_goal"
OLD = BASE / "exports/grpo_results.tar.gz"
SFT = ROOT / "runs/gpt_oss_teacher/audit/run/eval/gpt2_before/episodes.jsonl"
CACHE = NEW / "replay_evidence.json"
GOALS = ("place_table", "make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron")
STAGES = ("COLLECT_WOOD", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "COLLECT_STONE", "MAKE_STONE_PICKAXE", "COLLECT_IRON")
PRIMARY = ("sft", "slow_s0", "slow_s1")
SPLITS = ("confirm", "final")
TRAIN = ("legacy", "regular_s0", "slow_s0", "slow_s1")


def archive_rows(path, suffix):
    with tarfile.open(path, "r|gz") as t:
        for member in t:
            if member.name.endswith(suffix):
                yield from map(json.loads, t.extractfile(member))
                return
    raise FileNotFoundError((path, suffix))


def episodes(split, model):
    if split == "final" and model == "sft":
        with SFT.open("rb") as f:
            yield from map(json.loads, f)
    elif split == "final" and model in ("legacy", "legacy_best"):
        ck = "best" if model.endswith("_best") else "last"
        yield from archive_rows(OLD, f"/eval/{ck}/episodes.jsonl")
    else:
        yield from archive_rows(NEW / f"{split}_{model}.tar.gz", "/episodes.jsonl")


def training(model):
    path = OLD if model == "legacy" else NEW / f"gpt2_grpo_goal_{model}.tar.gz"
    return list(archive_rows(path, "/log.jsonl"))


def identity(row):
    return tuple(row[k] for k in ("goal", "map_seed", "env_seed", "gen_seed"))


def compact(e):
    unlock = {name: i for i, step in enumerate(e["steps"], 1) for name in step["new_achievements"]}
    if e["n_steps"] != len(e["steps"]) or (e["goal"].upper() in unlock) != e["goal_reached"]:
        raise ValueError(f"Inconsistent episode {e['episode_id']}")
    return dict(id=e["episode_id"], key=identity(e), goal=e["goal"], seed=e["map_seed"],
                won=e["goal_reached"], steps=e["n_steps"], ended=e["terminated_by"],
                unlock=unlock, actions=[s["action"] for s in e["steps"]],
                path=[s["pos"] for s in e["steps"]] if e["map_seed"] in (30238962, 30110952) else [],
                no_effect=sum(not s["state_changed"] for s in e["steps"]))


def check_maps(ref, other):
    if ref.keys() != other.keys() or any(ref[k]["key"] != other[k]["key"] for k in ref):
        raise ValueError("Unpaired GRPO maps or generation seeds")


def load_evals():
    data = {}
    seen = set()
    for split, labels in [
        ("confirm", (*PRIMARY, "legacy")),
        ("final", (*PRIMARY, "legacy", "regular_s0", "regular_s0_best", "slow_s0_best", "slow_s1_best", "legacy_best")),
        ("tune", ("regular", "slow")),
    ]:
        arms = data[split] = {}
        for label in labels:
            name = label + "_last" if split == "final" and label in TRAIN[1:] else label
            facts = [compact(x) for x in episodes(split, name)]
            by_id = {x["id"]: x for x in facts}
            if len(by_id) != 100 or Counter(x["goal"] for x in facts) != Counter({g: 20 for g in GOALS}):
                raise ValueError((split, label, "expected 20 unique episodes per goal"))
            if arms:
                check_maps(arms[labels[0]], by_id)
            arms[label] = by_id
        seeds = {row["seed"] for row in arms[labels[0]].values()}
        if len(seeds) != 100 or seeds & seen:
            raise ValueError("Map reuse across splits")
        seen.update(seeds)
    return data


def trajectory_key(e):
    return hashlib.sha256(json.dumps([e["key"], e["actions"]]).encode()).hexdigest()


def add_replay(data, cache):
    """Only add a visibility event when the replay matches this exact action sequence."""
    for split in SPLITS:
        for label in PRIMARY:
            for row in data[split][label].values():
                if row["goal"] not in GOALS[-2:]:
                    continue
                f = cache.get(f"{label}/{row['id']}", {})
                if f.get("digest") != trajectory_key(row) or f.get("goal_reached") != row["won"]:
                    raise ValueError(f"Run scripts/grpo_report_data.py to refresh {label}/{row['id']}")
                row["seen"] = {name: f[name] for name in ("STONE", "IRON")}
                row["adjacent"] = bool(f["after"] and f["after"]["next_to_iron"])


def reached(rows, goal, stage):
    def hit(e):
        if stage == "adjacent":
            return e["adjacent"]
        if stage in ("STONE", "IRON"):
            return e["seen"][stage] is not None
        return stage in e["unlock"]
    return sum(hit(e) for e in rows.values() if e["goal"] == goal)


def paired(before, after, goal=None):
    check_maps(before, after)
    wins, losses, common = [], [], []
    for k, a in before.items():
        if goal and a["goal"] != goal:
            continue
        if a["won"] and after[k]["won"]:
            common.append(k)
        elif a["won"]:
            losses.append(k)
        elif after[k]["won"]:
            wins.append(k)
    return wins, losses, common


def map_rows(arms):
    """Small, self-contained timeline per evaluated map, with one-based step numbers."""
    records = {goal: [] for goal in GOALS}
    for k, source in sorted(arms["sft"].items()):
        group = []
        for label in PRIMARY:
            row = arms[label][k]
            group.append(dict(steps=row["steps"], won=row["won"], end=row["ended"],
                              times=[row["unlock"].get(s) for s in STAGES],
                              ore=row.get("seen", {}).get("IRON"), empty=row["no_effect"]))
        records[source["goal"]].append(dict(seed=source["seed"], runs=group))
    return records


def replay():
    sys.path.insert(0, str(ROOT / "src"))
    from clat.iron import ticks_from_replay, episode_facts
    cache = json.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    for goal in ("collect_iron", "make_stone_pickaxe"):
        for split in SPLITS:
            for label in PRIMARY:
                name = label + "_last" if split == "final" and label != "sft" else label
                for episode in episodes(split, name):
                    if episode["goal"] != goal:
                        continue
                    row = compact(episode)
                    key = f"{label}/{row['id']}"
                    digest = trajectory_key(row)
                    if cache.get(key, {}).get("digest") == digest:
                        continue
                    ticks = ticks_from_replay(episode, {"max_steps":500, "end_on_goal":True})
                    facts = episode_facts(ticks, row["won"], row["ended"])
                    facts["digest"] = digest
                    for block, item in (("STONE", "MAKE_WOOD_PICKAXE"), ("IRON", "MAKE_STONE_PICKAXE")):
                        start = row["unlock"].get(item, len(ticks))
                        facts[block] = next((i for i,t in enumerate(ticks[start:], start+1)
                                             if any(block in line for line in t.blocks)), None)
                    cache[key] = facts
                    tmp = CACHE.with_suffix(".tmp")
                    tmp.write_text(json.dumps(cache, default=lambda v: v.item()), encoding="utf-8")
                    tmp.replace(CACHE)
                print(goal, split, label, len(cache), flush=True)


if __name__ == "__main__":
    replay()
