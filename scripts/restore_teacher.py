"""Verify the released teacher steps and restore the EpisodeStore used by pretraining."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from clat.env import obs_from_sparse, obs_hash


def verify(folder, out=None):
    rows = json.loads((folder/"manifest.json").read_bytes())
    stats = json.loads((folder/"stats.json").read_bytes())
    meta = {r["episode_id"]:r for r in map(json.loads,(folder/"episodes.jsonl").read_bytes().splitlines())}
    if len(meta) != len(rows) or len({r["map_seed"] for r in rows}) != len(rows):
        raise ValueError("Duplicate or missing episode")
    for row in rows:
        eid = row["episode_id"]
        if (not eid.replace("-","").replace("_","").isalnum()
                or any(meta[eid][k] != v for k,v in row.items())):
            raise ValueError(eid)
    if out:
        out.mkdir(parents=True,exist_ok=True)
    totals, episodes = Counter(), Counter()
    seen = set()
    for path in sorted((folder/"data").glob("*.jsonl.gz")):
        split = path.name.split(".")[0]
        current = None
        f = None
        try:
            with gzip.open(path,"rb") as stream:
                for line in stream:
                    r = json.loads(line)
                    eid = r["episode_id"]
                    m = meta[eid]
                    if current != eid:
                        if current is not None or eid in seen:
                            raise ValueError("Truncated or repeated episode")
                        current, step, prev = eid, 0, None
                        seen.add(eid)
                        episodes[split] += 1
                        if out:
                            dest = out/"episodes"/eid
                            dest.mkdir(parents=True,exist_ok=False)
                            (dest/"meta.json").write_text(json.dumps(m),encoding="utf-8")
                            f = (dest/"steps.jsonl").open("w",encoding="utf-8",newline="\n")
                    if (split != r["split"] or any(m[k]!=r[k] for k in ("split","gen_seed","map_seed","env_seed","goal","instruction"))
                            or m["source"]["id"] != r["teacher_id"] or step != r["step_id"]
                            or r["done"] != (step+1 == m["n_steps"]) or r["done"] != (r["terminated"] or r["truncated"])
                            or not r["slm_input"] or not r["raw_response"]
                            or (prev and r["obs_hash"] != prev)
                            or obs_hash(obs_from_sparse(r["observation_before"])) != r["obs_hash"]):
                        raise ValueError((eid,step))
                    if f:
                        decision = {k:r[k] for k in ("step_id","obs_hash","observation_before","slm_input","raw_response",
                                                       "parse_status","parsed_action","executed_action","fallback_noop")}
                        result = {k:r[k] for k in ("step_id","reward_env","new_achievements","terminated","truncated",
                                                    "terminated_by","goal_reached","state_changed","next_obs_hash")}
                        f.write(json.dumps(dict(kind="decision",**decision))+"\n")
                        f.write(json.dumps(dict(kind="outcome",**result))+"\n")
                    totals[split] += 1
                    step,prev = step+1,r["next_obs_hash"]
                    if r["done"]:
                        if m["goal_reached"] != r["goal_reached"]:
                            raise ValueError(eid)
                        if f:
                            f.close()
                            f = None
                        current = None
            if current is not None:
                raise ValueError("Truncated file")
        finally:
            if f:
                f.close()
    if (set(meta)!=seen or len(seen)!=stats["n_episodes_complete"] or sum(totals.values())!=stats["n_steps"]
            or episodes!=stats["split_distribution"]):
        raise ValueError((episodes,totals))
    print("Verified",dict(episodes),dict(totals),flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("--out",type=Path,help="Rebuild a training store in a fresh directory")
    args = ap.parse_args()
    verify(args.folder,args.out)
