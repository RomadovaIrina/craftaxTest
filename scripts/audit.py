"""Explanation-quality audit on a predefined random sample of teacher (or student) steps.

  1) draw the sample (fixed seed; stratified by goal x whether the episode reached its goal):
       python scripts/audit.py sample --store data/teacher/dataset --n 200 --out audit/dataset
     writes audit/dataset/sample.jsonl (frozen sample) and labels.csv (to fill in)
  2) label every row in labels.csv by hand, following docs/audit_rubric.md:
       obs_agreement, action_consistency, goal_relevance   each 1 (yes) / 0 (no) / blank (unsure)
     OR ask an LLM judge (clearly reported as machine labels, not human ones):
       python scripts/audit.py judge --dir audit/dataset --config configs/judge.json
  3) summarise:
       python scripts/audit.py summary --dir audit/dataset

Format validity is reported separately (dataset_stats.py). Agreement between the text and the
observation does not show that the explanation describes the model's actual decision process."""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.metrics import wilson  # noqa: E402
from clat.runs import read_jsonl, write_json  # noqa: E402

CRITERIA = ["obs_agreement", "action_consistency", "goal_relevance"]
JUDGE_PROMPT = """You are auditing one step of an agent playing Craftax. Judge ONLY from the text below.

[AGENT INPUT]
{slm_input}

[AGENT RESPONSE]
{response}

Answer with one JSON object and nothing else:
{{"obs_agreement": 0 or 1, "action_consistency": 0 or 1, "goal_relevance": 0 or 1, "note": "short reason"}}
obs_agreement: every factual claim in the reasoning about the map, inventory or status matches the input.
action_consistency: the chosen action is the one the reasoning argues for and does what the reasoning says.
goal_relevance: the reasoning explains how the move helps reach the stated goal (directly or as a needed step)."""

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
s = sub.add_parser("sample")
s.add_argument("--store", required=True)
s.add_argument("--n", type=int, default=200)
s.add_argument("--seed", type=int, default=0)
s.add_argument("--out", required=True)
for name in ("judge", "summary"):
    p = sub.add_parser(name)
    p.add_argument("--dir", required=True)
    if name == "judge":
        p.add_argument("--config", required=True, help="JSON with a 'teacher' block (openai_compat) for the judge model")
args = ap.parse_args()

if args.cmd == "sample":
    from clat.data import EpisodeStore
    out = Path(args.out)
    if (out / "sample.jsonl").exists():
        sys.exit("sample already drawn; the audit sample is frozen (delete the directory deliberately to redraw)")
    strata = defaultdict(list)
    for ep in EpisodeStore(args.store).iter_complete():
        m = ep["meta"]
        for st in ep["steps"]:
            if st["parse_status"] == "ok":  # explanation quality is judged on well-formed responses
                strata[(m["goal"], bool(m["goal_reached"]))].append((m["episode_id"], st["step_id"], m["goal"],
                                                                     m["goal_reached"], st))
    rng = random.Random(args.seed)
    keys = sorted(strata)
    per = max(1, args.n // len(keys))
    rows = []
    for k in keys:
        rows += rng.sample(strata[k], min(per, len(strata[k])))
    rest = [x for k in keys for x in strata[k] if x not in rows]
    rows += rng.sample(rest, min(len(rest), max(0, args.n - len(rows))))
    rng.shuffle(rows)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sample.jsonl", "w", encoding="utf-8") as f:
        for i, (eid, sid, goal, reached, st) in enumerate(rows):
            f.write(json.dumps({"audit_id": i, "episode_id": eid, "step_id": sid, "goal": goal,
                                "episode_goal_reached": reached, "slm_input": st["slm_input"],
                                "response": st["raw_response"], "executed_action": st["executed_action"],
                                "state_changed": st.get("state_changed"), "reward_env": st.get("reward_env")},
                               ensure_ascii=False) + "\n")
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audit_id", *CRITERIA, "note", "labeller"])
        for i in range(len(rows)):
            w.writerow([i, "", "", "", "", ""])
    write_json(out / "sample_meta.json", {"store": args.store, "n": len(rows), "seed": args.seed,
                                          "strata": {f"{g}|reached={r}": len(v) for (g, r), v in strata.items()},
                                          "per_stratum_target": per})
    print(f"wrote {len(rows)} rows to {out}")

elif args.cmd == "judge":
    from clat.teacher import make_teacher
    d = Path(args.dir)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    judge = make_teacher(cfg["teacher"])
    done = {r["audit_id"] for r in read_jsonl(d / "judge_raw.jsonl")}
    with open(d / "judge_raw.jsonl", "a", encoding="utf-8") as f:
        for row in read_jsonl(d / "sample.jsonl"):
            if row["audit_id"] in done:
                continue
            msg = [{"role": "user", "content": JUDGE_PROMPT.format(slm_input=row["slm_input"], response=row["response"])}]
            resp = judge.respond({"teacher_messages": msg})
            f.write(json.dumps({"audit_id": row["audit_id"], "raw": resp.text, "judge": judge.teacher_id}) + "\n")
            f.flush()
    with open(d / "labels_judge.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audit_id", *CRITERIA, "note", "labeller"])
        for r in read_jsonl(d / "judge_raw.jsonl"):
            try:
                j = json.loads(r["raw"][r["raw"].index("{"): r["raw"].rindex("}") + 1])
                w.writerow([r["audit_id"], *[j.get(c, "") for c in CRITERIA], j.get("note", ""), f"LLM-judge:{r['judge']}"])
            except ValueError:
                w.writerow([r["audit_id"], "", "", "", "unparseable judge output", f"LLM-judge:{r['judge']}"])
    print("wrote", d / "labels_judge.csv", "(machine labels: report them as such)")

else:
    d = Path(args.dir)
    sample = {r["audit_id"]: r for r in read_jsonl(d / "sample.jsonl")}
    out = {"n_sample": len(sample)}
    for fname in ("labels.csv", "labels_judge.csv"):
        if not (d / fname).exists():
            continue
        rows = list(csv.DictReader(open(d / fname, encoding="utf-8")))
        res = {"labellers": sorted({r["labeller"] for r in rows if r["labeller"]})}
        for c in CRITERIA:
            vals = [int(r[c]) for r in rows if str(r[c]).strip() in ("0", "1")]
            lo, hi = wilson(sum(vals), len(vals)) if vals else (None, None)
            res[c] = {"labelled": len(vals), "yes": sum(vals), "rate": sum(vals) / len(vals) if vals else None,
                      "ci_low": lo, "ci_high": hi}
        allv = [r for r in rows if all(str(r[c]).strip() in ("0", "1") for c in CRITERIA)]
        res["all_three"] = {"labelled": len(allv),
                            "rate": sum(all(r[c] == "1" for c in CRITERIA) for r in allv) / len(allv) if allv else None}
        res["error_examples"] = [{"audit_id": int(r["audit_id"]), "failed": [c for c in CRITERIA if r[c] == "0"],
                                  "note": r["note"], "response": sample[int(r["audit_id"])]["response"],
                                  "goal": sample[int(r["audit_id"])]["goal"]}
                                 for r in rows if any(r[c] == "0" for c in CRITERIA)][:10]
        out[fname] = res
    write_json(d / "summary.json", out)
    print(json.dumps({k: ({c: v[c]["rate"] for c in CRITERIA} | {"labelled": v[CRITERIA[0]]["labelled"]})
                      if isinstance(v, dict) else v for k, v in out.items()}, indent=1))
