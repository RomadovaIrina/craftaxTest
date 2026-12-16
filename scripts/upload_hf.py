"""Package an episode store and upload it as a PRIVATE Hugging Face dataset.

    python scripts/upload_hf.py --store data/teacher/dataset --stats runs/stats/dataset.json \
        --package dist/hf_dataset                       # build the folder only (no network)
    python scripts/upload_hf.py ... --repo <user>/<name> --upload [--reviewer <hf-username>]

The token is read from the HF_TOKEN environment variable. The repository is created private.
Nothing is uploaded without --upload, and synthetic stub data is refused. Adding a reviewer as a
collaborator is done in the Hugging Face web UI (Settings -> Collaborators); the script only
prints the reminder, so that access is granted by the account owner."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore  # noqa: E402
from clat.env import obs_from_sparse, obs_hash  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--stats", required=True, help="output of scripts/dataset_stats.py for this store")
ap.add_argument("--package", default="dist/hf_dataset")
ap.add_argument("--audit", default=None, help="audit directory (sample.jsonl, labels*.csv, summary.json) to include")
ap.add_argument("--repo", default=None)
ap.add_argument("--upload", action="store_true")
ap.add_argument("--reviewer", default=None)
args = ap.parse_args()

if "synthetic" in Path(args.store).parts:
    sys.exit("refusing to package synthetic stub data as a demonstration dataset")
stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
pkg = Path(args.package)
if stats["synthetic"] or stats["n_incomplete"]:
    sys.exit("requires a complete real teacher store")
if pkg.exists() and any(pkg.iterdir()):
    sys.exit("Use an empty package directory to keep previous exports intact")
(pkg / "data").mkdir(parents=True)
files = {}
n_steps = 0
splits, step_counts, seeds = Counter(), Counter(), set()
manifest = []
with ExitStack() as stack:
    meta = stack.enter_context((pkg / "episodes.jsonl").open("w",encoding="utf-8"))
    for ep in EpisodeStore(args.store).iter_complete():
        m = ep["meta"]
        split = m["split"]
        if split not in ("train","val","test","final_eval","validation"):
            raise ValueError(f"Unknown split {split}")
        if split not in files:
            files[split] = stack.enter_context(gzip.open(pkg / "data" / f"{split}.jsonl.gz","wt",
                                                       compresslevel=4,encoding="utf-8",newline="\n"))
        row = {k:m[k] for k in ("episode_id","split","goal","map_seed","env_seed","gen_seed")}
        manifest.append(row)
        if m["map_seed"] in seeds or m["n_steps"] != len(ep["steps"]) or not ep["steps"]:
            raise ValueError(m["episode_id"])
        seeds.add(m["map_seed"])
        splits[split] += 1
        meta.write(json.dumps(m,ensure_ascii=False)+"\n")
        for i,st in enumerate(ep["steps"]):
            if st["step_id"] != i or obs_hash(obs_from_sparse(st["observation_before"])) != st["obs_hash"]:
                raise ValueError((m["episode_id"],i,"observation"))
            done = st["terminated"] or st["truncated"]
            if done != (i == len(ep["steps"])-1):
                raise ValueError((m["episode_id"],i,"episode boundary"))
            rec = dict(row, instruction=m["instruction"], teacher_id=m["source"]["id"],
                       episode_goal_reached=m["goal_reached"],episode_len=m["n_steps"],done=done)
            for key in ("step_id","observation_before","slm_input","raw_response","parse_status","parsed_action",
                        "executed_action","fallback_noop","reward_env","new_achievements","state_changed",
                        "terminated","terminated_by","truncated","obs_hash","next_obs_hash","goal_reached"):
                rec[key] = st[key]
            files[split].write(json.dumps(rec,ensure_ascii=False,separators=(",",":"))+"\n")
            step_counts[split] += 1
            n_steps += 1
if splits != stats["split_distribution"] or n_steps != stats["n_steps"] or len(seeds) != stats["n_episodes_complete"]:
    raise ValueError((splits,n_steps,len(seeds)))
(pkg/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
shutil.copy(args.stats, pkg / "stats.json")
if args.audit:
    shutil.copytree(args.audit, pkg / "audit")
sr = [r for r in stats["achievement_sr"] if r["episodes"]]
card = f"""---
license: other
task_categories: [text-generation]
language: [en]
configs:
- config_name: default
  data_files:
{chr(10).join(f"  - split: {'validation' if s=='val' else s}{chr(10)}    path: data/{s}.jsonl.gz" for s in sorted(files))}
---
# CL-AT teacher demonstrations for full Craftax (Craftax-Symbolic-v1)

One row per environment step. Reconstruct the 8,268-element float32 `observation_before` by
setting a zero vector of length `size` at positions `idx` to `val`. The observation hash is
the first 16 hex characters of SHA-256 over that vector's bytes. Step IDs start at zero.
The map seeds and episode splits are in `manifest.json`. The original split label `val`
is displayed as `validation` on the Hub. Step counts by split are {dict(step_counts)}.
`slm_input` is the text the student model sees (goal + rendered
observation); `raw_response` is the teacher's unmodified output in the format
`<reasoning>...</reasoning><action>...</action>`. Invalid responses are kept and flagged
(`parse_status`, `fallback_noop`: NOOP was executed); they are excluded from supervised training
by the training code, not removed here.

- Teacher: `{", ".join(stats["teacher_ids"])}`; prompt version `{", ".join(stats["prompt_versions"])}`
- Episodes: {stats["n_episodes_complete"]} complete ({stats["n_incomplete"]} incomplete, not included); steps: {n_steps:,}
- Splits are by episode (each episode has its own map seed): {stats["split_distribution"]}
- Goals: {stats["goal_distribution"]}
- Assigned-goal success rate over all episodes: {100 * stats["goal_sr_overall"]:.1f}%
- Valid format rate (both tags and a known action): {100 * stats["valid_format_rate"]:.1f}%
- Protocol: {stats["protocols"]}

Achievements unlocked in at least one episode (episodes / total): {", ".join(f"{r['achievement']} {r['episodes']}/{r['n']}" for r in sr)}.
All 67 achievements, including zeros, are in `stats.json`. `episodes.jsonl` holds per-episode metadata.
The explanations were checked on a random sample (`audit/`, if present); agreement between an
explanation and the observation does not show that it describes the model's actual decision process.
"""
(pkg / "README.md").write_text(card, encoding="utf-8")
print(f"packaged {n_steps:,} steps in {sorted(files)} -> {pkg}")

if args.upload:
    if not args.repo:
        sys.exit("--upload needs --repo <user>/<name>")
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(args.repo).private:
        sys.exit("refusing to upload teacher trajectories to a public dataset")
    api.upload_folder(folder_path=str(pkg), repo_id=args.repo, repo_type="dataset")
    info = api.dataset_info(args.repo)
    assert info.private, "repository is not private"
    print(f"uploaded to https://huggingface.co/datasets/{args.repo} (private={info.private})")
    if args.reviewer:
        print(f"now add '{args.reviewer}' under Settings -> Collaborators of the dataset and confirm they can open it")
