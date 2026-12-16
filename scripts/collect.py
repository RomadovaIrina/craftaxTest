"""Collect (or resume) teacher episodes from a manifest.

    python scripts/collect.py --config configs/collect_pilot.json [--limit 1] [--workers 4]

Episodes are independent and may run in parallel threads; steps inside an episode are
sequential. Completed episodes are skipped, partial ones are resumed with verified replay.
Synthetic (stub) data must use a root under data/synthetic/, never data/teacher/."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import signal  # noqa: E402

from clat.data import (  # noqa: E402
    STOP, DeadlineReached, EpisodeLocked, EpisodeStore, ReplayMismatch, balanced_order, load_json, run_episode,
)
from clat.env import NOOP_ID, CraftaxAdapter  # noqa: E402
from clat.teacher import make_teacher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--warmup-first", action="store_true", help="finish the first episode before starting workers")
ap.add_argument("--order", choices=["manifest", "balanced"], default="manifest",
                help="balanced: every prefix has the manifest's split and goal proportions")
ap.add_argument("--deadline", type=float, default=None,
                help="unix time: start no new episode after it and leave running ones partial (resumable)")
ap.add_argument("--steal-locks", action="store_true", help="only after confirming no other run is alive")
args = ap.parse_args()

cfg = load_json(args.config)
is_stub = cfg["teacher"]["type"] == "stub"
root = Path(cfg["out_root"])
if is_stub != ("synthetic" in root.parts):
    sys.exit("refusing: stub data must go under data/synthetic/, real teacher data must not")
rows = load_json(cfg["manifest"])
rows = [r for r in rows if r["split"] in cfg.get("splits", [r["split"]])]
if cfg.get("core30_only"):
    rows = [r for r in rows if r.get("core30")]
if args.order == "balanced":
    rows = balanced_order(rows)
rows = rows[: args.limit] if args.limit else rows
store = EpisodeStore(root)
protocol = cfg["protocol"]
src = {"id": None, "config": {k: v for k, v in cfg["teacher"].items() if "key" not in k.lower()}}


def one(row):
    teacher = make_teacher(cfg["teacher"])  # one client per episode/thread
    meta = {**src, "id": teacher.teacher_id, "generation_config": teacher.generation_config,
            **getattr(teacher, "meta", {})}
    try:
        return run_episode(store, row, teacher, protocol, meta, steal_lock=args.steal_locks, deadline=args.deadline)
    except DeadlineReached:
        return {"episode_id": row["episode_id"], "aborted": "deadline"}
    except (EpisodeLocked, ReplayMismatch) as e:  # one unusable episode must not stop the others
        return {"episode_id": row["episode_id"], "error": type(e).__name__, "detail": str(e)}


def _stop(signum, frame):  # `timeout`/kill: finish the step in flight, release every lock, start nothing new
    STOP.set()


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)

errors = 0
if rows and args.workers > 1:
    first = rows[0]
    logger = sys.stderr
    print("Warming Craftax reset and step on the main thread.", file=logger, flush=True)
    CraftaxAdapter(first["goal"], first["map_seed"], first["env_seed"],
                   max_steps=protocol["max_steps"], end_on_goal=protocol["end_on_goal"]).step(NOOP_ID)
    print("Craftax warm-up complete.", file=logger, flush=True)
if rows and args.warmup_first:
    res = one(rows[0])
    errors += "error" in res
    print(json.dumps(res), flush=True)
    rows = rows[1:]
with ThreadPoolExecutor(max_workers=args.workers) as ex:
    for res in ex.map(one, rows):
        errors += "error" in res
        print(json.dumps(res), flush=True)
if STOP.is_set():
    sys.exit("stopped by a signal; partial episodes are resumable")
if errors:
    sys.exit(f"{errors} episode(s) were locked by a live run or do not match their recorded protocol (see 'error' lines)")
