"""Matched pre-GRPO baseline for the frozen 60-map navigation evaluation."""
import argparse
import json
from pathlib import Path
import tarfile
import time

import grpo_spatial60 as job
from grpo_spatial import ROOT, Sampler, save, sha

OUT = ROOT / "runs/grpo_sft60"
PLAN = OUT / "plan.json"
AUDIT = OUT / "replay"


def training_start(label):
    base = ROOT / "runs/cleanrl_comparison/grpo_goal"
    archive = base / f"gpt2_grpo_goal_{label}.tar.gz"
    receipts = {name:h for h,name in (r.split() for r in (base/"receipts.sha256").read_text().splitlines() if r)}
    if sha(archive) != receipts[archive.name]:
        raise ValueError(f"Unverified archive {archive}")
    with tarfile.open(archive) as tar:
        info, = [m for m in tar if m.name.endswith("/summary.json")]
        return json.load(tar.extractfile(info))["init"]


def prepare():
    from clat.runs import state_hash
    before = job.read(job.ref.PLAN)["checkpoints"]["sft"]
    panel = job.read(job.PLAN)
    job.validate_plan(panel)
    if job.read(job.OUT / "summary.json")["plan"] != sha(job.PLAN):
        raise ValueError("Unverified GRPO panel")
    if sha(ROOT/before[0]) != before[1]:
        raise ValueError("SFT checkpoint checksum mismatch")
    initial = state_hash(Sampler(ROOT/before[0]).net.state_dict())
    starts = {m:training_start(m) for m in job.MODELS}
    for checkpoint in starts.values():
        if checkpoint["policy_hash"] != initial or Path(checkpoint["init_ckpt"]) != Path(before[0]):
            raise ValueError("Both runs must start from the exact evaluated weights")
    hashes = panel["hashes"].copy()
    for path in (job.PLAN,Path(__file__).resolve(),ROOT/"scripts/check_grpo_spatial60.py"):
        hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    spec = dict(panel, hashes=hashes, checkpoints={"sft":before}, initial_policy=initial,
                grpo_init=starts,
                primary="Iron success: last GRPO vs shared SFT, both with memory and search, per seed.",
                secondary=["GRPO vs SFT without help and with memory alone", "stages", "steps on common successes"])
    job.validate_plan(spec)
    AUDIT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and job.read(PLAN) != spec:
        raise ValueError("Existing plan differs")
    save(PLAN,spec)
    print("Both initial policies match", initial, len(spec["rows"]), "maps", sha(PLAN))


def path_for(row):
    return OUT / f"{row['id']}_sft.json"


def run():
    import torch
    from filelock import FileLock, Timeout
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, digest = job.read(PLAN), sha(PLAN)
    job.validate_plan(spec)
    model = Sampler(ROOT / spec["checkpoints"]["sft"][0])
    with torch.inference_mode():
        for row in spec["rows"]:
            path = path_for(row)
            if path.exists():
                continue
            lock = FileLock(str(path)+".lock")
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
            try:
                if path.exists():
                    continue
                t, before = time.monotonic(), model.calls
                print("start",row["id"],flush=True)
                results = job.play(row,model)
                seconds = time.monotonic()-t
                save(path,dict(plan=digest, model="sft", row=row, results=results,
                               calls=model.calls-before,duration_s=seconds))
                print("done", row["id"], [int(results[k]["iron"]) for k in job.ARMS],
                      model.calls-before, round(seconds,1), flush=True)
            finally:
                lock.release()
    print("queue complete",flush=True)


def audit(watch):
    from check_grpo_spatial60 import replay
    from grpo_spatial60_report import verify
    spec, digest = job.read(PLAN), sha(PLAN)
    job.validate_plan(spec)
    pending = list(spec["rows"])
    last = time.monotonic()
    while pending:
        for row in pending.copy():
            path = path_for(row)
            if not path.exists():
                continue
            dst, h = AUDIT/path.name, sha(path)
            if not dst.exists() or job.read(dst)["digest"] != h:
                runs = verify(job.read(path),row,"sft",digest)
                lengths = {arm:replay(row,arm,runs[arm]) for arm in job.ARMS}
                save(dst,dict(digest=h,steps=lengths))
            pending.remove(row)
            last = time.monotonic()
            print(row["id"], "verified", 60-len(pending),flush=True)
        if pending:
            if not watch or time.monotonic()-last > 900:
                raise RuntimeError(f"Awaiting {len(pending)} SFT maps")
            time.sleep(3)
    print("verified all 180 trajectories",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ("prepare","run","audit","watch"):
        mode.add_argument("--"+name,action="store_true")
    args = ap.parse_args()
    if args.prepare:
        prepare()
    elif args.run:
        run()
    else:
        audit(args.watch)
