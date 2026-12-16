"""Statistics of a recorded episode store (teacher zero-shot, pilot, or the 1,000-episode dataset).

    python scripts/dataset_stats.py --store data/teacher/pilot_dev --out runs/stats/pilot_dev.json \
        [--price-in 3 --price-out 14 --currency RUB] [--project-episodes 1000]

Reports per-achievement SR over ALL episodes (zeros included), assigned-goal SR, episode
lengths, format validity, action distribution, ineffective actions, token usage, latency,
retries, the supervised-filter removal counts, and (with prices per million tokens) the
measured cost and its projection to a full collection."""
import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore  # noqa: E402
from clat.env import ACTION_NAMES  # noqa: E402
from clat.metrics import achievement_sr, goal_sr  # noqa: E402
from clat.runs import write_json  # noqa: E402
from clat.sft import examples_from_episodes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-example-bytes", type=int, default=3000)
ap.add_argument("--price-in", type=float, default=None, help="per 1M input tokens")
ap.add_argument("--price-out", type=float, default=None, help="per 1M output tokens")
ap.add_argument("--currency", default="RUB")
ap.add_argument("--project-episodes", type=int, default=1000)
args = ap.parse_args()

store = EpisodeStore(args.store)
eps = list(store.iter_complete())
all_dirs = [d for d in (Path(args.store) / "episodes").iterdir() if d.is_dir()]
if not eps:
    sys.exit("no complete episodes")
steps = [s for e in eps for s in e["steps"]]
metas = [e["meta"] for e in eps]
lens = [m["n_steps"] for m in metas]
status = Counter(s["parse_status"] for s in steps)
usage_in = sum((s.get("usage") or {}).get("prompt_tokens", 0) for s in steps)
usage_out = sum((s.get("usage") or {}).get("completion_tokens", 0) for s in steps)
lat = [s["latency_s"] for s in steps if s.get("latency_s")]
kept, removed = examples_from_episodes(eps, args.max_example_bytes)
resp_bytes = [len(s["raw_response"].encode("utf-8")) for s in steps]
slm_bytes = [len(s["slm_input"].encode("utf-8")) for s in steps]
wall = [m["finished_at"] - m["started_at"] for m in metas if m.get("finished_at")]

out = {
    "store": args.store, "synthetic": "synthetic" in Path(args.store).parts,
    "teacher_ids": sorted({m["source"]["id"] for m in metas}),
    "prompt_versions": sorted({m["teacher_prompt_version"] for m in metas}),
    "protocols": [dict(t) for t in {tuple(sorted(m["protocol"].items())) for m in metas}],
    "n_episodes_complete": len(eps), "n_episode_dirs": len(all_dirs), "n_incomplete": len(all_dirs) - len(eps),
    "n_steps": len(steps), "resumed_episodes": sum(m.get("resumes", 0) > 0 for m in metas),
    "goal_distribution": dict(Counter(m["goal"] for m in metas)),
    "split_distribution": dict(Counter(m["split"] for m in metas)),
    "achievement_sr": achievement_sr([m["achievements"] for m in metas]),
    "goal_sr": goal_sr(metas),
    "goal_sr_overall": sum(m["goal_reached"] for m in metas) / len(metas),
    "episode_len": {"mean": statistics.mean(lens), "median": statistics.median(lens), "min": min(lens),
                    "max": max(lens), "hist_edges": list(range(0, max(lens) + 51, 50)),
                    "hist": [sum(a <= x < a + 50 for x in lens) for a in range(0, max(lens) + 1, 50)]},
    "ended": {"goal": sum(m["terminated_by"] == "goal" for m in metas),
              "env": sum(m["terminated_by"] == "env" for m in metas), "truncated": sum(m["truncated"] for m in metas)},
    "parse_status": dict(status), "valid_format_rate": status["ok"] / len(steps),
    "both_tags_rate": 1 - (status["missing_tags"] + status["duplicate_tags"] + status["extra_text"]) / len(steps),
    "fallback_noop_rate": sum(s["fallback_noop"] for s in steps) / len(steps),
    "ineffective_valid_rate": sum((not s["fallback_noop"]) and not s["state_changed"] for s in steps) / len(steps),
    "action_distribution": {ACTION_NAMES[a]: c for a, c in Counter(s["executed_action"] for s in steps).most_common()},
    "finish_reasons": dict(Counter(str(s.get("finish_reason")) for s in steps)),
    "response_bytes": {"mean": statistics.mean(resp_bytes), "p95": sorted(resp_bytes)[int(0.95 * len(resp_bytes))],
                       "max": max(resp_bytes)},
    "slm_input_bytes": {"mean": statistics.mean(slm_bytes), "max": max(slm_bytes)},
    "supervised_filter": {"kept": len(kept), "removed": removed, "max_example_bytes": args.max_example_bytes},
    "usage": {"prompt_tokens": usage_in, "completion_tokens": usage_out,
              "prompt_tokens_per_step": usage_in / len(steps), "completion_tokens_per_step": usage_out / len(steps)},
    "latency_s": {"mean": statistics.mean(lat), "p95": sorted(lat)[int(0.95 * len(lat))]} if lat else None,
    "attempts": {"retried_calls": sum(s.get("attempts", 1) > 1 for s in steps),
                 "errors": dict(Counter(e for s in steps for e in s.get("errors", [])))},
    "episode_wall_s_mean": statistics.mean(wall) if wall else None,
}
if args.price_in is not None and args.price_out is not None:
    cost = usage_in / 1e6 * args.price_in + usage_out / 1e6 * args.price_out
    per_ep = cost / len(eps)
    out["cost"] = {"currency": args.currency, "measured_total": cost, "per_episode": per_ep, "per_step": cost / len(steps),
                   f"projected_{args.project_episodes}_episodes": per_ep * args.project_episodes,
                   "projected_calls": statistics.mean(lens) * args.project_episodes,
                   "projected_sequential_hours": (statistics.mean(wall) * args.project_episodes / 3600) if wall else None,
                   "note": "projection assumes the same goal mix and episode lengths as the measured episodes"}
write_json(args.out, out)
show = {k: out[k] for k in ("n_episodes_complete", "n_steps", "goal_sr_overall", "valid_format_rate", "episode_len",
                             "ended", "usage", "latency_s", "supervised_filter")}
show["episode_len"] = {k: v for k, v in show["episode_len"].items() if "hist" not in k}
print(show)
if "cost" in out:
    print(out["cost"])
