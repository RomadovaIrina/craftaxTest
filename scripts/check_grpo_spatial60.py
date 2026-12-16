"""Replay each arm independently from reset. Check event times and every navigation edit."""
import argparse
import time

import grpo_spatial60 as job

AUDIT = job.OUT / "replay"


def replay(row, arm, saved):
    from clat.env import CraftaxAdapter, CENTER, decode_observation
    from clat.iron import MINING_PICKAXES
    from relative_switch import Controller
    env = CraftaxAdapter("collect_iron", row["map_seed"], row["env_seed"],
                         max_steps=500, end_on_goal=True)
    ctl = Controller("iron")
    pick = seen = adjacent = prev = None
    changes = {t:(raw,move) for t,raw,move in saved["overrides"]}
    assert len(changes) == len(saved["overrides"])
    for t, act in enumerate(saved["actions"], 1):
        assert not env.done
        view = decode_observation(env.obs)
        if view.pickaxe in MINING_PICKAXES:
            for i, line in enumerate(view.blocks):
                for j, b in enumerate(line):
                    if b == "IRON":
                        seen = seen or t
                        if abs(i-CENTER[0])+abs(j-CENTER[1]) == 1:
                            adjacent = adjacent or t
        proposal = job.ref.moves(ctl,view,prev)[arm]
        if t in changes:
            raw, move = changes[t]
            assert raw != move and proposal == move == act and pick and t > pick
        elif proposal is not None:
            assert act == proposal
        res = env.step(act)
        if "MAKE_STONE_PICKAXE" in res.new_achievements:
            pick = t
        prev = act
    got = dict(pick=pick, ore=seen, adjacent=adjacent, steps=env.t, resets=ctl.resets,
               iron=bool(env.goal_reached), end=res.terminated_by or "limit")
    if not env.done or any(saved[k] != v for k,v in got.items()):
        raise ValueError(f"{row['id']} {arm} replay mismatch: {got}")
    return env.t


def check(watch):
    from grpo_spatial60_report import verify
    spec, digest = job.read(job.PLAN), job.ref.sha(job.PLAN)
    job.validate_plan(spec)
    AUDIT.mkdir(exist_ok=True)
    pending = {(r["id"],m):r for r in spec["rows"] for m in job.MODELS}
    last = time.monotonic()
    while pending:
        for key,row in list(pending.items()):
            eid, model = key
            src = job.result_path(row, model)
            if not src.exists():
                continue
            dst = AUDIT / src.name
            h = job.ref.sha(src)
            if not dst.exists() or job.read(dst)["digest"] != h:
                runs = verify(job.read(src), row, model, digest)
                lengths = {arm:replay(row, arm, runs[arm]) for arm in job.ARMS}
                job.ref.save(dst, dict(digest=h, steps=lengths))
            del pending[key]
            last = time.monotonic()
            print(eid, model, "verified", 120-len(pending), flush=True)
        if pending:
            if not watch or time.monotonic()-last > 900:
                raise RuntimeError(f"Awaiting {len(pending)} map/checkpoint pairs")
            time.sleep(3)
    print("verified all 360 trajectories", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    check(parser.parse_args().watch)
