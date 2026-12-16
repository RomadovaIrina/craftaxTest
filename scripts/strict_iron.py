"""Run independent, observation-only iron evaluations on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import torch
from spatial_switch import Policy, STRIDE, SHA
from relative_switch import ARMS, Controller
from clat.iron import GOAL, MINING_PICKAXES
from clat.env import CraftaxAdapter, decode_observation
from clat.metrics import paired_comparison

ROOT = Path("runs/strict_iron")
PLAN = ROOT / "plan.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    ROOT.mkdir(exist_ok=True, parents=True)
    rng = random.Random(1212202683)
    used = set()
    for path in [*Path("manifests").glob("*.json"), *Path("runs").rglob("*manifest*.json")]:
        data = json.loads(path.read_bytes())
        if isinstance(data, list):
            used.update(r["map_seed"] for r in data if isinstance(r, dict) and "map_seed" in r)
    rows = []
    for i in range(60):
        m, e, g = rng.sample(range(100000000, 2000000000), 3)
        assert m not in used
        used.add(m)
        rows.append(dict(id=f"iron-{i:02}", map_seed=m, env_seed=e, gen_seed=g))
    sources = ["docs/strict_iron.md", "scripts/strict_iron.py", "scripts/relative_switch.py",
               "scripts/spatial_switch.py", "scripts/early_switch.py", "src/clat/explore.py",
               "src/clat/env.py", "src/clat/rules.py", "src/clat/prompts.py"]
    with PLAN.open("x") as f:
        json.dump(dict(rows=rows, checkpoint=SHA, arms=ARMS,
                       hashes={s:digest(s) for s in sources}), f, indent=2)
    print("Frozen", digest(PLAN))


def episode(row, arm, policy):
    env = CraftaxAdapter(GOAL, row["map_seed"], row["env_seed"], max_steps=500, end_on_goal=True)
    controller = Controller(arm)
    actions, forced = [], []
    ore = pick = None
    while not env.done:
        view = decode_observation(env.obs)
        goal, move = controller.decide(view, actions[-1] if actions else None)
        tick = len(actions)
        if move is None:
            move = policy.from_obs(env.obs, goal, row["gen_seed"] + STRIDE*tick)
        else:
            forced.append([tick, controller.need])
        if view.pickaxe in MINING_PICKAXES and ore is None and any("IRON" in line for line in view.blocks):
            ore = tick
        actions.append(int(move))
        result = env.step(int(move))
        if pick is None and "MAKE_STONE_PICKAXE" in result.new_achievements:
            pick = len(actions)
    return dict(**row, arm=arm, iron=bool(env.goal_reached), pick=pick, ore=ore,
                steps=len(actions), actions=actions, forced=forced, resets=controller.resets)


def summarize(rows):
    groups = {a:{} for a in ARMS}
    for row in rows:
        rec = json.loads((ROOT / (row["id"]+".json")).read_bytes())
        assert rec["plan"] == digest(PLAN)
        for a in ARMS:
            d = rec[a]
            assert d["arm"] == a and all(d[k] == v for k,v in row.items())
            assert 0 < d["steps"] == len(d["actions"]) <= 500
            groups[a][row["id"]] = d
    assert len(groups["iron"]) == 60
    stats = {}
    for a,g in groups.items():
        stats[a] = dict(pick=sum(r["pick"] is not None for r in g.values()),
                        ore=sum(r["ore"] is not None for r in g.values()),
                        iron=sum(r["iron"] for r in g.values()),
                        forced=sum(len(r["forced"]) for r in g.values()),
                        steps=sum(r["steps"] for r in g.values()),
                        resets=sum(r["resets"] for r in g.values()))
    sr = {a:{k:r["iron"] for k,r in g.items()} for a,g in groups.items()}
    pairs = {a:paired_comparison(sr[a], sr["search"]) for a in ("iron","known")}
    summary = json.dumps(dict(n=60, arms=stats, pairs=pairs, plan=digest(PLAN)), indent=2)
    print(summary)
    (ROOT/"summary.json").write_text(summary)


@torch.inference_mode()
def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    args = ap.parse_args()
    if args.freeze:
        return freeze()
    plan = json.loads(PLAN.read_bytes())
    assert all(digest(p)==h for p,h in plan["hashes"].items())
    if args.report:
        return summarize(plan["rows"])
    torch.set_num_threads(2)
    policy = Policy()
    for row in plan["rows"][args.shard::args.parts]:
        path = ROOT / (row["id"]+".json")
        if path.exists():
            continue
        rec = dict(plan=digest(PLAN))
        for a in ARMS:
            print(row["id"], a, flush=True)
            rec[a] = episode(row, a, policy)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(path)
    print("complete", flush=True)


if __name__ == "__main__":
    run()
