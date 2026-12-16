"""Paired, post-pickaxe navigation interventions on the two existing GRPO panels.

Run --prepare, then --parts N --shard i for each worker. No paid resources.
Use archived policy samples only along an identical history. From the first
changed action generate every response, even when navigation overrides it.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time

import grpo_report_data as data

ROOT = data.ROOT
sys.path.insert(0, str(ROOT / "src"))
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CLAT_STUDENT_PROMPT"] = "student-v3"
OUT = ROOT / "runs/grpo_spatial"
PLAN = OUT / "plan.json"
ARMS = ("control", "memory", "search")
MODELS = ("slow_s0", "slow_s1", "sft")
TARGET = "collect_iron"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def prepare():
    (OUT / "ckpts").mkdir(parents=True, exist_ok=True)
    receipts = {name: h for h, name in (s.split() for s in (data.NEW/"receipts.sha256").read_text().splitlines() if s)}
    original = json.loads((ROOT / "runs/strict_iron/plan.json").read_bytes())
    paths = {"sft": ROOT / "runs/v8/gpt2.pt"}
    assert sha(paths["sft"]) == original["checkpoint"]
    for name, digest in original["hashes"].items():
        assert sha(ROOT / name) == digest, name
    for model in MODELS[:2]:
        path = data.NEW / f"gpt2_grpo_goal_{model}.tar.gz"
        assert sha(path) == receipts[path.name]
        with tarfile.open(path) as t:
            last, = [m for m in t if m.name.endswith("/last.pt") and m.isfile()]
            paths[model] = OUT / "ckpts" / (model + ".pt")
            paths[model].write_bytes(t.extractfile(last).read())
    cases = []
    seen = set()
    for split in data.SPLITS:
        groups = {}
        for label in MODELS:
            src = label + "_last" if split == "final" and label != "sft" else label
            if split != "final" or label != "sft":
                path = data.NEW / f"{split}_{src}.tar.gz"
                assert sha(path) == receipts[path.name]
            group = groups[label] = {}
            for e in data.episodes(split, src):
                if e["goal"] != TARGET:
                    continue
                r = data.compact(e)
                assert r["id"] not in group
                # Only the current sampled action, its token count and replay checks.
                group[r["id"]] = dict(key=r["key"], won=r["won"],
                    pick=r["unlock"].get("MAKE_STONE_PICKAXE"),
                    log=[[s["action"], s["response_tokens"], s["new_achievements"],
                          s["terminated"], s["truncated"], s["state_changed"]] for s in e["steps"]])
            assert len(group) == 20
            data.check_maps(groups[MODELS[0]], group)
        for eid in sorted(groups["sft"]):
            seed = groups["sft"][eid]["key"][1]
            assert seed not in seen
            seen.add(seed)
            cases.append(dict(id=eid, split=split, models={m: groups[m][eid] for m in MODELS}))
    sources = [*original["hashes"], "scripts/grpo_spatial.py", "src/clat/generate.py",
               "src/clat/iron.py", "src/clat/models/gpt2.py", "src/clat/evaluate.py"]
    plan = dict(arms=ARMS, checkpoints={m:[str(p.relative_to(ROOT)),sha(p)] for m,p in paths.items()},
                hashes={s:sha(ROOT/s) for s in sources}, cases=cases)
    if PLAN.exists() and json.loads(PLAN.read_bytes()) != json.loads(json.dumps(plan)):
        raise ValueError("Existing plan differs. Keep its results separate.")
    save(PLAN, plan)
    print("Paired maps", len(cases), sha(PLAN))


class Sampler:
    def __init__(self, path):
        from clat.evaluate import load_policy
        model, self.tok, blob = load_policy(path, "cpu")
        assert blob["arch"] == "gpt2"
        self.net = getattr(model, "lm", model).eval()
        self.calls = 0

    def __call__(self, obs, rng):
        import torch
        from clat.env import GOALS
        from clat.generate import _sample_rows, generate_batch, prompt_ids, STOP_SEQ
        from clat.prompts import executed_action, parse_response, student_prompt
        p = prompt_ids(self.tok, student_prompt(obs, GOALS[TARGET][0]))
        if self.calls == 0:
            check = torch.Generator().set_state(rng.get_state())
        ids = torch.tensor([p])
        past, buf = None, b""
        for _ in range(min(1024, self.net.cfg.n_ctx - len(p))):
            out = self.net(ids, past=past, use_cache=True)
            lp = out["logits"][:, -1].float().log_softmax(-1)
            t = int(_sample_rows(lp, [rng])[0])
            if t == self.tok.eos_id:
                break
            buf += self.tok.token_bytes[t]
            if STOP_SEQ in buf or len(buf) >= 1024:
                break
            ids, past = torch.tensor([[t]]), out["past"]
        if self.calls == 0:
            ref = generate_batch(self.net, self.tok, [p], generators=[check])[0]
            assert ref.response_bytes == buf and torch.equal(check.get_state(), rng.get_state())
        self.calls += 1
        return int(executed_action(parse_response(buf.decode("utf-8", "replace")))[0])


def moves(controller, view, prev):
    from clat.iron import MINING_PICKAXES
    from early_switch import guide
    # Discard the optional subgoal. The language model always sees collect_iron.
    _, explore = controller.decide(view, prev)
    route = None
    if view.pickaxe in MINING_PICKAXES:
        route = guide(controller.grid, (controller.r, controller.c, view.floor), view, "IRON", True)
    else:
        assert explore is None
    return dict(control=None, memory=route, search=explore)


def fork(state):
    import torch
    env = copy.copy(state["env"])
    env.unlocked = env.unlocked.copy()
    return dict(state, env=env, controller=copy.deepcopy(state["controller"]),
                actions=state["actions"].copy(), overrides=state["overrides"].copy(),
                rng=torch.Generator().set_state(state["rng"].get_state()))


def play(row, model):
    import torch
    from clat.env import CraftaxAdapter, decode_observation, CENTER
    from clat.iron import MINING_PICKAXES
    from relative_switch import Controller, DELTAS
    goal, map_seed, env_seed, gen_seed = row["key"]
    assert goal == TARGET
    env = CraftaxAdapter(goal, map_seed, env_seed, max_steps=500, end_on_goal=True)
    stack = [dict(env=env, controller=Controller("iron"), arms=ARMS,
                  rng=torch.Generator().manual_seed(gen_seed), actions=[], overrides=[],
                  pick=None, ore=None, adjacent=None)]
    results = {}
    while stack:
        s = stack.pop()
        env, ctl = s["env"], s["controller"]
        step = env.t + 1
        view = decode_observation(env.obs)
        proposed = moves(ctl, view, s["actions"][-1] if s["actions"] else None)
        if view.pickaxe in MINING_PICKAXES:
            if any("IRON" in line for line in view.blocks):
                s["ore"] = s["ore"] or step
            if any(view.blocks[CENTER[0]+dr][CENTER[1]+dc] == "IRON" for dr, dc in DELTAS.values()):
                s["adjacent"] = s["adjacent"] or step
        if not s["overrides"]:
            raw, ntok, *checks = row["log"][env.t]
            # One CPU float64 draw per response token in generate_batch.
            torch.rand(ntok, dtype=torch.float64, generator=s["rng"])
        else:
            raw = model(env.obs, s["rng"])
        branches = {}
        for arm in s["arms"]:
            move = proposed[arm]
            branches.setdefault(raw if move is None else int(move), []).append(arm)
        for left, (move, arms) in enumerate(branches.items(), 1):
            branch = s if left == len(branches) else fork(s)
            branch["arms"] = arms
            if raw != move:
                assert move in DELTAS and branch["pick"] and step > branch["pick"]
                branch["overrides"].append([step, raw, move])
            branch["actions"].append(move)
            e = branch["env"]
            res = e.step(move)
            if not branch["overrides"]:
                assert [res.new_achievements, res.terminated, res.truncated, res.state_changed] == checks
            if "MAKE_STONE_PICKAXE" in res.new_achievements:
                branch["pick"] = step
            if not e.done:
                stack.append(branch)
                continue
            for arm in arms:
                results[arm] = {k: branch[k] for k in ("actions","overrides","pick","ore","adjacent")}
                results[arm].update(steps=step, iron=bool(e.goal_reached), resets=branch["controller"].resets)
    base = results["control"]
    assert base["iron"] == row["won"] and base["actions"] == [x[0] for x in row["log"]]
    assert all(r["pick"] == row["pick"] for r in results.values())
    return results


def worker(parts, shard):
    import torch
    torch.set_num_threads(2)
    plan = json.loads(PLAN.read_bytes())
    digest = sha(PLAN)
    assert 0 <= shard < parts and all(sha(ROOT/k) == v for k,v in plan["hashes"].items())
    models = {}
    for label, (path, h) in plan["checkpoints"].items():
        assert sha(ROOT/path) == h
        models[label] = Sampler(ROOT/path)
    start = time.perf_counter()
    with torch.inference_mode():
        for case in plan["cases"][shard::parts]:
            for label in MODELS:
                path = OUT / f"{case['id']}_{label}.json"
                if path.exists():
                    assert json.loads(path.read_bytes())["plan"] == digest
                    continue
                row = case["models"][label]
                result = play(row, models[label])
                save(path, dict(plan=digest, model=label, id=case["id"], key=row["key"], results=result))
                print(round(time.perf_counter()-start,1), case["id"], label,
                      [int(result[a]["iron"]) for a in ARMS], models[label].calls, flush=True)
    print("complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    args = ap.parse_args()
    prepare() if args.prepare else worker(args.parts, args.shard)
