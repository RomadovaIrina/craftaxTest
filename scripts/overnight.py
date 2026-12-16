"""Planner and morning summary for the time-boxed overnight run (run_overnight.sh).

    plan     size the run from MEASURED numbers on this machine: teacher steps per second and episode
             length (from the teacher episodes already on disk) and student speed (GPU preflight)
    ppo      after the pre-RL evaluation: is there time for PPO, and with which equal step budget
    summary  what was planned, what was actually done, the comparison table, what remains

Nothing here invents a number: every estimate names the file it came from, and when a measurement
is missing the plan says which default was assumed."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore, balanced_order, load_json  # noqa: E402
from clat.env import GOALS  # noqa: E402
from clat.runs import write_json  # noqa: E402

RESP_BYTES = 400  # student response cap used overnight (teacher reasoning is capped at 240 characters)
DEFAULT_SPD = {"gpt2": 0.25, "hybrid": 0.45}  # s per decision, only if the preflight has no measurement
DEFAULT_SFT = {"gpt2": 0.10, "hybrid": 0.20}  # s per update of 32 examples, same condition


def metas(store_root):
    d = Path(store_root) / "episodes"
    return [load_json(p) for p in sorted(d.glob("*/meta.json"))] if d.exists() else []


def teacher_measurement(root: Path, model: str):
    """Steps per second (wall clock, with the concurrency that was used) and episode length per goal."""
    times, eps = [], []
    for sub in ("pilot_dev", "zeroshot", "dataset"):
        st = EpisodeStore(root / sub) if (root / sub / "episodes").exists() else None
        for m in metas(root / sub):
            if m.get("source", {}).get("config", {}).get("model") != model:
                continue
            times += [r["wall_time"] for r in st.read_records(m["episode_id"]) if r["kind"] == "decision"]
            if m["status"] == "complete":
                eps.append(m)
    if len(times) < 200 or not eps:
        return None
    times.sort()
    active = sum(b - a for a, b in zip(times, times[1:]) if b - a <= 60)  # pauses between runs excluded
    by_goal = {g: [m["n_steps"] for m in eps if m["goal"] == g] for g in GOALS}
    overall = statistics.mean(m["n_steps"] for m in eps)
    return {"steps_per_s": len(times) / max(active, 1e-9), "decisions_measured": len(times), "episodes_measured": len(eps),
            "mean_len": {g: (statistics.mean(v) if v else None) for g, v in by_goal.items()}, "mean_len_overall": overall,
            "goal_sr": {g: (sum(m["goal_reached"] for m in eps if m["goal"] == g), len(by_goal[g])) for g in GOALS},
            "invalid_rate": sum(m["n_invalid"] for m in eps) / max(1, sum(m["n_steps"] for m in eps))}


def student_speed(preflight_path):
    pf = load_json(preflight_path)["checks"] if Path(preflight_path).exists() else {}
    spd, sft, src = {}, {}, {}
    for a in ("gpt2", "hybrid"):
        g = pf.get(f"throughput_generation_{a}", {})
        measured = g.get("projected_s_per_decision_at_300_bytes")
        if g.get("status") == "pass" and measured is not None:
            spd[a] = measured * RESP_BYTES / 300
            src[f"gen_{a}"] = "preflight"
        else:
            spd[a], src[f"gen_{a}"] = DEFAULT_SPD[a], "ASSUMED default (no preflight measurement)"
        t = pf.get(f"throughput_sft_{a}", {})
        per32 = [v["s_per_step"] * 32 / int(k[2:]) for k, v in t.items() if k.startswith("mb") and isinstance(v, dict)]
        if t.get("status") == "pass" and per32:
            sft[a], src[f"sft_{a}"] = statistics.median(per32), "preflight"
        else:
            sft[a], src[f"sft_{a}"] = DEFAULT_SFT[a], "ASSUMED default (no preflight measurement)"
    return spd, sft, src


def cmd_plan(a):
    cfg = load_json(a.collect_config)
    root, model, max_steps = Path(cfg["out_root"]).parent, cfg["teacher"]["model"], cfg["protocol"]["max_steps"]
    tm = teacher_measurement(root, model)
    if tm is None:
        sys.exit(f"no measured teacher episodes for model {model} under {root}: run the pilot first "
                 f"(PILOT_ONLY=1 bash run_all.sh teacher); the plan is built from measured throughput only")
    spd, sft, src = student_speed(a.preflight)
    n_eval = 30
    eval_worst = sum(n_eval * max_steps * spd[x] for x in ("gpt2", "hybrid")) / 60  # nobody reaches a goal
    fixed = a.startup_min + 10  # teacher start/stop, statistics, report
    window = min(a.total_min - fixed - a.train_min - 0.7 * eval_worst,
                 a.hard_min - fixed - a.train_min - eval_worst - 10)
    if window < 20:
        sys.exit(f"no room for collection: worst-case evaluation alone is {eval_worst:.0f} min "
                 f"(max_steps {max_steps}); raise --total-min or lower the evaluation cost")
    ln = {g: tm["mean_len"][g] or float(max_steps) for g in GOALS}  # unmeasured goal: assume the step limit
    budget_steps = window * 60 * tm["steps_per_s"] * a.safety
    done_ds = {m["episode_id"] for m in metas(root / "dataset") if m["status"] == "complete"}
    done_zs = {m["episode_id"] for m in metas(root / "zeroshot") if m["status"] == "complete"}
    zs_rows = [r for r in load_json("manifests/final_eval.json") if r.get("core30")]
    used = sum(ln[r["goal"]] for r in zs_rows if r["episode_id"] not in done_zs)
    order, prefix, new = balanced_order(load_json("manifests/dataset.json")), 0, 0
    for r in order:
        cost = 0 if r["episode_id"] in done_ds else ln[r["goal"]]
        if used + cost > budget_steps:
            break
        used, prefix, new = used + cost, prefix + 1, new + (cost > 0)
    prefix -= prefix % 10
    sel = order[:prefix]
    n_train = sum(r["split"] == "train" for r in sel)
    ex = sum(ln[r["goal"]] for r in sel if r["split"] == "train") * (1 - tm["invalid_rate"])
    upd = ex / 32
    per_epoch = sum(upd * sft[x] * 1.25 for x in ("gpt2", "hybrid")) / 60
    epochs = int(max(1, min(a.max_epochs, a.train_min // max(per_epoch, 1e-9))))
    plan = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "teacher_model": model, "max_steps": max_steps,
            "workers": a.workers, "budget_min": {"target_total": a.total_min, "hard_total": a.hard_min, "fixed": fixed,
                                                 "collection_window": round(window, 1), "train": a.train_min,
                                                 "eval_pre_worst_case": round(eval_worst, 1)},
            "measured": {"teacher": tm, "student_s_per_decision": spd, "student_s_per_update_of_32": sft, "sources": src},
            "collection": {"order": "balanced", "dataset_prefix": prefix, "already_complete": len(done_ds & {r["episode_id"] for r in sel}),
                           "train_episodes": n_train, "zeroshot_to_collect": sum(r["episode_id"] not in done_zs for r in zs_rows),
                           "expected_teacher_steps": round(used), "safety_factor": a.safety},
            "training": {"epochs": epochs, "expected_examples": round(ex), "expected_min_per_epoch_both_models": round(per_epoch, 2),
                         "timeout_min_each": round(max(15, a.train_min * 0.75))},
            "evaluation": {"episodes": n_eval, "manifest": "final_eval core30 (the teacher zero-shot maps)",
                           "max_response_bytes": RESP_BYTES, "timeout_min": {x: round(n_eval * max_steps * spd[x] / 60 * 1.15 + 5) for x in spd}},
            "remains_after_tonight": [f"{1000 - prefix} of the 1,000 dataset episodes", "the pure H-Net student",
                                      "the 70 final-evaluation episodes outside the core 30",
                                      "PPO R3 (ratio loss); R1/R2 only if time was left", "audit labels, Hugging Face upload"]}
    if prefix < 50:
        plan["warning"] = "fewer than 50 dataset episodes fit: the teacher is too slow or its episodes too long for one night"
    write_json(a.out, plan)
    print(json.dumps({k: plan[k] for k in ("budget_min", "collection", "training", "evaluation")}, indent=1), file=sys.stderr)
    print(f"N_PREFIX={prefix} EPOCHS={epochs} WINDOW_S={int(window * 60)} MAX_STEPS={max_steps} RESP={RESP_BYTES} "
          f"T_TRAIN={plan['training']['timeout_min_each']} T_EVAL_gpt2={plan['evaluation']['timeout_min']['gpt2']} "
          f"T_EVAL_hybrid={plan['evaluation']['timeout_min']['hybrid']}")


def cmd_ppo(a):
    """Equal env-step budget for R2 (GPT-2) and R1 (hybrid), or 0 when it does not fit."""
    s = {x: load_json(Path(a.eval_root) / f"{x}_pre" / "summary.json") for x in ("gpt2", "hybrid")}
    post = sum(v["wall_s"] for v in s.values()) * 1.15 + 120
    left = a.seconds_left - post - 300
    per_step = sum(v["decision_latency_s_mean"] for v in s.values()) * 2.5  # rollout + update + dev evaluation
    budget = int(left / per_step) if left > 0 else 0
    budget -= budget % 1000
    # A rerun keeps the budget fixed by the first launch: R1 and R2 must get the same number of
    # environment steps, and train_ppo.py only resumes a run whose config is unchanged.
    prev = load_json(a.out) if Path(a.out).exists() else {}
    fixed = prev.get("budget_env_steps", 0) > 0
    if fixed:
        budget = prev["budget_env_steps"]
    out = {"budget_fixed_by_earlier_launch": fixed, "seconds_left": a.seconds_left, "post_eval_s": round(post), "s_per_env_step_both_runs": round(per_step, 3),
           "budget_env_steps": budget if budget >= a.min_steps else 0, "min_steps": a.min_steps,
           "per_run_timeout_min": round(left / 60 / 2) if left > 0 else 0}
    write_json(a.out, out)
    print(f"PPO_STEPS={out['budget_env_steps']} T_PPO={out['per_run_timeout_min']}")


def cmd_summary(a):
    root, plan = Path(a.root), load_json(Path(a.root) / "plan.json")
    troot = Path(a.teacher_root)
    ds = [m for m in metas(troot / "dataset")]
    comp = [m for m in ds if m["status"] == "complete"]
    L = ["# Overnight run", "", f"Teacher: `{plan['teacher_model']}`; step limit {plan['max_steps']}.", "",
         "## Dataset collected", "",
         f"- complete episodes: **{len(comp)}** of 1,000 (planned prefix {plan['collection']['dataset_prefix']}); "
         f"left partial at the deadline: {len(ds) - len(comp)} (resumable; they are the slower episodes, so the "
         f"complete set leans toward shorter games if this number is not small)",
         "- per split: " + ", ".join(f"{sp} {sum(m['split'] == sp for m in comp)}" for sp in ("train", "val", "test")),
         "- per goal (reached / complete): " + ", ".join(
             f"{g} {sum(m['goal_reached'] for m in comp if m['goal'] == g)}/{sum(m['goal'] == g for m in comp)}" for g in GOALS), ""]
    cols = {}
    zs = [m for m in metas(troot / "zeroshot") if m["status"] == "complete"]
    if zs:
        cols[f"teacher zero-shot (n={len(zs)})"] = {g: (sum(m["goal_reached"] for m in zs if m["goal"] == g), sum(m["goal"] == g for m in zs)) for g in GOALS}
    extra = {}
    for name in ("gpt2_pre", "hybrid_pre", "r2_post", "r1_post"):
        p = root / "eval" / name / "summary.json"
        if p.exists():
            s = load_json(p)
            cols[f"{name} (n={s['n_episodes']})"] = {r["goal"]: (r["episodes"], r["n"]) for r in s["goal_sr"]}
            extra[name] = s
    L += ["## Goal success on the 30 held-out core maps (episodes reached / played)", "",
          "| Goal | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    L += [f"| {g} | " + " | ".join(f"{c[g][0]}/{c[g][1]}" for c in cols.values()) + " |" for g in GOALS]
    L += ["", "30 episodes (6 per goal) give wide intervals: read this as a first comparison, not a final result.", ""]
    if extra:
        L += ["| Run | valid output | mean return | mean length | out tokens | s per decision |", "|---|---|---|---|---|---|"]
        L += [f"| {n} | {100 * s['valid_output_rate']:.1f}% | {s['return_env_mean']:.2f} | {s['episode_len_mean']:.0f} | "
              f"{s['tokens_out_mean']:.0f} | {s['decision_latency_s_mean']:.3f} |" for n, s in extra.items()]
    for arch in ("gpt2", "hybrid"):
        p = root / "pretrain" / f"{arch}_s0" / "summary.json"
        L.append(f"- pretraining {arch}: " + (f"finished, {load_json(p)['counters']['updates']} updates, "
                                               f"best validation bits/byte {load_json(p)['counters'].get('best_val_bpb')}"
                                               if p.exists() else "DID NOT FINISH (timeout or error; see logs)"))
    st = (root / "status.txt").read_text(encoding="utf-8") if (root / "status.txt").exists() else ""
    L += ["", "## Stages", "", "```", st.strip(), "```", "", "## Not done tonight", ""] + [f"- {x}" for x in plan["remains_after_tonight"]]
    text = "\n".join(L) + "\n"
    (root / "summary.md").write_text(text, encoding="utf-8")
    (root / "overnight_note.html").write_text(
        "<p><strong>Time-boxed overnight run.</strong> " + f"{len(comp)} of the planned 1,000 teacher episodes were collected "
        f"(balanced over goals and splits); students were evaluated on the 30 core held-out maps with a student response cap of "
        f"{plan['evaluation']['max_response_bytes']} bytes. Remaining work: " + "; ".join(plan["remains_after_tonight"]) + ".</p>",
        encoding="utf-8")
    print(text)


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("plan")
p.add_argument("--collect-config", default="configs/collect_dataset.json")
p.add_argument("--preflight", default="runs/preflight/gpu_preflight.json")
p.add_argument("--total-min", type=float, default=400)
p.add_argument("--hard-min", type=float, default=470)
p.add_argument("--train-min", type=float, default=50)
p.add_argument("--startup-min", type=float, default=8)
p.add_argument("--max-epochs", type=int, default=10)
p.add_argument("--safety", type=float, default=0.85)
p.add_argument("--workers", type=int, default=16)
p.add_argument("--out", default="runs/overnight/plan.json")
p = sub.add_parser("ppo")
p.add_argument("--eval-root", default="runs/overnight/eval")
p.add_argument("--seconds-left", type=float, required=True)
p.add_argument("--min-steps", type=int, default=10000)
p.add_argument("--out", default="runs/overnight/ppo_plan.json")
p = sub.add_parser("summary")
p.add_argument("--root", default="runs/overnight")
p.add_argument("--teacher-root", default="data/teacher")
args = ap.parse_args()
{"plan": cmd_plan, "ppo": cmd_ppo, "summary": cmd_summary}[args.cmd](args)
