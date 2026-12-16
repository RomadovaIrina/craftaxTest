"""Matched GRPO reward comparison, LR selection on dev only, then held-out evaluation.

Run with the project Python from the repo root. This queue owns no rental credentials.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

BASE = Path("runs/grpo_goal")
EXPORT = BASE / "exports"
ARMS = ("regular", "slow")
SFT = Path("runs/v8/gpt2.pt")
LEGACY = Path("runs/grpo/ppo/gpt2_verl_grpo_s0/last.pt")


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def note(message):
    line = time.strftime("%Y-%m-%dT%H:%M:%S%z") + " " + message
    print(line, flush=True)
    with (BASE / "status.txt").open("a") as f:
        print(line, file=f)


def manifests():
    sys.path.insert(0, str(Path("src").resolve()))
    from clat.data import check_manifests, make_manifest
    dev, extra, final = [read(Path("manifests") / f"{m}.json") for m in ("dev", "dev_large", "final_eval")]
    used = {r["map_seed"] for r in dev + extra + final}
    new = {}
    for label, family in (("tune", "dev"), ("confirm", "final_eval")):
        rows = make_manifest(family, 20, rng_seed=20261215, id_prefix=f"grpo_{label}",
                             exclude_map_seeds=used)
        used.update(r["map_seed"] for r in rows)
        new[label] = rows
    check_manifests(dev, extra, final, *new.values())
    paths = {"final": Path("manifests/final_eval.json")}
    for name, rows in new.items():
        path = BASE / f"{name}.json"
        if path.exists() and read(path) != rows:
            raise RuntimeError(f"Refusing to replace {path}")
        write(path, rows)
        paths[name] = path
    return paths


def export(name, paths):
    """Immutable per-stage files so the laptop can sync while the GPU is busy."""
    dst = EXPORT / f"{name}.tar.gz"
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        with tarfile.open(tmp, "w:gz", compresslevel=2) as t:
            for path in paths:
                t.add(path)
        tmp.replace(dst)
    digest = dst.with_suffix(".sha256")
    if not digest.exists():
        with dst.open("rb") as f:
            value = hashlib.file_digest(f, "sha256").hexdigest()
        write(digest, {"name": dst.name, "sha256": value, "bytes": dst.stat().st_size})


def train(arm, seed):
    name = f"gpt2_grpo_goal_{arm}_s{seed}"
    folder = BASE / "ppo" / name
    # If already trained, the trainer resumes at the budget and verifies the config.
    subprocess.run(["bash", "run_grpo_goal.sh", arm, str(seed)], check=True)
    export(name, [folder, BASE / f"{name}.log"])
    return folder


def verify_eval(out, manifest, ckpt):
    s = read(out / "summary.json")
    if (s["student_prompt_version"] != "student-v3" or s["ckpt"] != str(ckpt)
            or s["manifest"] != str(manifest) or s["n_episodes"] != 100):
        raise ValueError(f"Unexpected evaluation setup in {out}")
    expected = {r["episode_id"]: r for r in read(manifest)}
    seen = set()
    wins = iron = 0
    with (out / "episodes.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            eid = row["episode_id"]
            if eid in seen or any(row[k] != expected[eid][k] for k in ("map_seed","env_seed","gen_seed","goal")):
                raise ValueError(f"Mismatched evaluation episode {eid}")
            seen.add(eid)
            wins += int(row["goal_reached"])
            iron += int(row["goal"] == "collect_iron" and row["goal_reached"])
    if len(seen) != 100 or seen != expected.keys() or abs(wins/100 - s["goal_sr_overall"]) > 1e-8:
        raise ValueError(f"Bad evaluation count in {out}")
    return {"wins": wins, "iron": iron}


def evaluate(paths, split, label, ckpt):
    tag = f"{split}_{label}"
    out = BASE / "eval" / tag
    if not (out / "summary.json").exists():
        note(f"start {tag}")
        cmd = [sys.executable, "-u", "scripts/evaluate.py", "--config", "configs/eval_final.json",
               "--ckpt", str(ckpt), "--out", str(out), "--set", "device=cuda", f"manifest={paths[split]}"]
        with (BASE / f"{tag}.log").open("a") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    counts = verify_eval(out, paths[split], ckpt)
    note(f"{tag} {counts['wins']}/100 iron {counts['iron']}/20")
    export(tag, [out, BASE / f"{tag}.log"])
    return counts


def choose(dev_counts):
    # All five tasks receive equal weight. On a tie take the smaller LR.
    if set(dev_counts) != set(ARMS):
        raise ValueError("Both LR candidates are required")
    return max(ARMS, key=lambda a: (dev_counts[a]["wins"], a == "slow"))


def run(deadline):
    paths = manifests()
    export("protocol", [*paths.values(), "manifests/dev.json", "manifests/dev_large.json",
                        "configs/grpo_gpt2.json", "configs/eval_final.json", "run_grpo_goal.sh",
                        "scripts/grpo_goal_queue.py", "scripts/train_ppo.py", "scripts/evaluate.py",
                        "src/clat/grpo.py", "src/clat/ppo.py", "src/clat/verl_grpo.py", "src/clat/VERL_LICENSE"])
    # Wait for the independently started first job to release its lock. Never overlap jobs.
    import fcntl
    with (BASE / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
    models, counts = {}, {}
    for arm in ARMS:
        models[arm] = train(arm, 0)
        counts[arm] = evaluate(paths, "tune", arm, models[arm] / "last.pt")
    winner = choose(counts)
    selection = {"criterion": "tune wins (last), tie to slow", "tune": counts, "selected": winner}
    choice = BASE / "selection.json"
    if choice.exists() and read(choice) != selection:
        raise RuntimeError("Selection changed on resume")
    write(choice, selection)
    export("selection", [choice])
    note(f"locked LR {winner} before final evaluation")
    # Preserve the matched comparison even when the remaining budget is tight.
    for arm in ARMS:
        evaluate(paths, "final", f"{arm}_s0_last", models[arm] / "last.pt")
    endpoints = [("sft", SFT), (winner+"_s0", models[winner] / "last.pt"), ("legacy", LEGACY)]
    for label, ckpt in endpoints:
        evaluate(paths, "confirm", label, ckpt)
    second = BASE / "ppo" / f"gpt2_grpo_goal_{winner}_s1"
    if (second / "summary.json").exists() or deadline - time.time() >= 85 * 60:
        models["repeat"] = train(winner, 1)
        evaluate(paths, "confirm", winner+"_s1", models["repeat"] / "last.pt")
        evaluate(paths, "final", winner+"_s1_last", models["repeat"] / "last.pt")
    else:
        note("insufficient remaining time for seed 1 and evaluations")
    for arm in (winner, "repeat", next(a for a in ARMS if a != winner)):
        if arm in models and deadline - time.time() > 15 * 60:
            label = winner + "_s1" if arm == "repeat" else arm + "_s0"
            evaluate(paths, "final", label + "_best", models[arm] / "best.pt")
    note("queue complete")
    export("summary", [BASE / "status.txt", choice, *sorted((BASE / "eval").glob("*/summary.json"))])


if __name__ == "__main__":
    import fcntl
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", type=float, required=True, help="Unix time of the external budget guard")
    args = ap.parse_args()
    os.environ.update(CLAT_STUDENT_PROMPT="student-v3", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1")
    EXPORT.mkdir(parents=True, exist_ok=True)
    with (BASE / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.deadline)
