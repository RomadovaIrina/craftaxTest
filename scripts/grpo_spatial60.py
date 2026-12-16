"""Re-evaluate post-pickaxe navigation from scratch on the strict_iron seeds.

Run --prepare once. Start one or more workers with --run. Results are atomic
and workers skip finished or in-progress games. Each map is paired across
the three interventions and both frozen final checkpoints.
"""
import argparse
import json
import time
from pathlib import Path

import grpo_spatial as ref

ROOT = ref.ROOT
OUT = ROOT / "runs/grpo_spatial60"
PLAN = OUT / "plan.json"
ORIGINAL = ROOT / "runs/strict_iron/plan.json"
MODELS = ("slow_s0", "slow_s1")
ARMS = ref.ARMS


def read(p):
    return json.loads(p.read_bytes())


def validate_rows(rows, previous):
    if len(rows) != 60 or len({r["id"] for r in rows}) != 60:
        raise ValueError("Expected 60 unique episode IDs")
    seeds = {row["map_seed"] for row in rows}
    if len(seeds) != 60 or seeds.intersection(previous):
        raise ValueError("Duplicate map or overlap with the original 40")


def prepare():
    original, previous = read(ORIGINAL), read(ref.PLAN)
    if ref.sha(ORIGINAL) != read(ORIGINAL.parent / "summary.json")["plan"]:
        raise ValueError("The strict panel has changed")
    validate_rows(original["rows"], {r["models"]["sft"]["key"][1] for r in previous["cases"]})
    for row in original["rows"]:
        record = read(ORIGINAL.parent / (row["id"]+".json"))
        assert record["plan"] == ref.sha(ORIGINAL)
        assert all(record[a][k] == v for a in original["arms"] for k,v in row.items())
    assert previous["arms"] == list(ARMS)
    checkpoints = {m:previous["checkpoints"][m] for m in MODELS}
    assert len({c[1] for c in checkpoints.values()}) == 2
    hashes = previous["hashes"].copy()
    assert all(hashes[k] == v for k,v in original["hashes"].items())
    for p in (ORIGINAL, ref.PLAN, Path(__file__).resolve()):
        hashes[p.relative_to(ROOT).as_posix()] = ref.sha(p)
    spec = dict(rows=original["rows"], arms=ARMS, checkpoints=checkpoints, hashes=hashes,
                prompt="student-v3", goal=ref.TARGET, max_steps=500, temperature=1.0,
                generation="free, per-episode RNG, one draw per token including overwritten responses",
                primary="paired search vs control per training seed, 60 maps each, no pooling",
                secondary=["memory vs control", "search vs memory", "iron seen, adjacent, steps on common wins"])
    validate_plan(spec)
    OUT.mkdir(exist_ok=True)
    if PLAN.exists() and read(PLAN) != json.loads(json.dumps(spec)):
        raise ValueError("Frozen plan mismatch")
    ref.save(PLAN, spec)
    print("Fixed 60 maps, 2 checkpoints, 3 conditions.", ref.sha(PLAN))


def validate_plan(spec):
    for path, digest in [*spec["hashes"].items(), *spec["checkpoints"].values()]:
        if ref.sha(ROOT/path) != digest:
            raise ValueError(f"Digest mismatch: {path}")
    if spec["rows"] != read(ORIGINAL)["rows"]:
        raise ValueError("Map/environment/sampling seeds changed")


def play(row, model):
    import torch
    from clat.env import CraftaxAdapter, decode_observation, CENTER
    from clat.iron import MINING_PICKAXES
    from relative_switch import Controller, DELTAS
    env = CraftaxAdapter(ref.TARGET, row["map_seed"], row["env_seed"], max_steps=500, end_on_goal=True)
    stack = [dict(env=env, controller=Controller("iron"), arms=ARMS,
                  rng=torch.Generator().manual_seed(row["gen_seed"]), actions=[], overrides=[],
                  pick=None, ore=None, adjacent=None)]
    results = {}
    while stack:
        state = stack.pop()
        env, ctl = state["env"], state["controller"]
        step = env.t + 1
        view = decode_observation(env.obs)
        proposals = ref.moves(ctl, view, state["actions"][-1] if state["actions"] else None)
        if view.pickaxe in MINING_PICKAXES:
            if any("IRON" in line for line in view.blocks):
                state["ore"] = state["ore"] or step
            if any(view.blocks[CENTER[0]+dr][CENTER[1]+dc] == "IRON" for dr, dc in DELTAS.values()):
                state["adjacent"] = state["adjacent"] or step
        # All arms consume the model sample, including when a move replaces it.
        # Share identical histories only. Fork RNG, memory and game before stepping.
        raw = model(env.obs, state["rng"])
        branches = {}
        for arm in state["arms"]:
            move = proposals[arm]
            branches.setdefault(raw if move is None else int(move), []).append(arm)
        for i, (move, arms) in enumerate(branches.items(), 1):
            branch = state if i == len(branches) else ref.fork(state)
            branch["arms"] = arms
            if raw != move:
                assert move in DELTAS and branch["pick"] and step > branch["pick"]
                branch["overrides"].append([step, raw, move])
            branch["actions"].append(move)
            e = branch["env"]
            res = e.step(move)
            if "MAKE_STONE_PICKAXE" in res.new_achievements:
                branch["pick"] = step
            if not e.done:
                stack.append(branch)
                continue
            for arm in arms:
                results[arm] = {k:branch[k] for k in ("actions","overrides","pick","ore","adjacent")}
                results[arm].update(steps=step, iron=bool(e.goal_reached), resets=branch["controller"].resets,
                                    end=res.terminated_by or "limit")
    assert len(results) == 3 and not results["control"]["overrides"]
    assert len({r["pick"] for r in results.values()}) == 1
    return results


def result_path(row, label):
    return OUT / f"{row['id']}_{label}.json"


def worker():
    import torch
    from filelock import FileLock, Timeout
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, digest = read(PLAN), ref.sha(PLAN)
    validate_plan(spec)
    models = {k:ref.Sampler(ROOT / p) for k,(p,_) in spec["checkpoints"].items()}
    start = time.monotonic()
    with torch.inference_mode():
        for row in spec["rows"]:
            for label, model in models.items():
                path = result_path(row,label)
                if path.exists():
                    continue
                try:
                    with FileLock(str(path)+".lock", timeout=0):
                        if path.exists():
                            continue
                        t, before = time.monotonic(), model.calls
                        print("start", row["id"], label, flush=True)
                        results = play(row, model)
                        calls, duration = model.calls-before, time.monotonic()-t
                        ref.save(path, dict(plan=digest, model=label, row=row, results=results,
                                            calls=calls, duration_s=duration))
                        print("done", row["id"], label, [int(results[k]["iron"]) for k in ARMS],
                              calls, round(duration,2), round(time.monotonic()-start,1), flush=True)
                except Timeout:
                    continue
    print("queue complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--prepare", action="store_true")
    cmd.add_argument("--run", action="store_true")
    args = parser.parse_args()
    prepare() if args.prepare else worker()
