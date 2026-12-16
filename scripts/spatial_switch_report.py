"""Paired dev analysis. Only compare completed maps with matching seeds and prefixes."""
import csv
import json
import statistics
import tarfile
from pathlib import Path
from clat.metrics import paired_comparison

out = Path("runs/spatial_switch")
with tarfile.open("runs/memup/replica/second/spatial_results.tgz") as archive:
    base = {(x["episode_id"], x["arm"]): x for x in map(json.loads, archive.extractfile("spatial/episodes.jsonl"))}
arms = ["subgoal","memory","weighted","handoff","remember"]
records = {arm:{} for arm in arms}
traces = {}
for path in sorted(out.glob("devL-*.json")):
    eid = path.stem
    row = json.loads(path.read_bytes())
    ref = base[eid,"weighted"]
    for arm in arms[:3]:
        records[arm][eid] = base[eid,arm]
    traces[eid] = row["weighted_trace"]
    for x in row["results"]:
        assert x["arm"] in arms[3:] and x["episode_id"] == eid
        assert all(x[k] == ref[k] for k in ["map_seed","env_seed","gen_seed","pick","ore"])
        assert x["actions"][:ref["ore"]] == ref["actions"][:ref["ore"]]
        assert len(x["actions"]) == x["steps"] <= 500
        assert not x["iron"] or x["adjacent"] is not None
        records[x["arm"]][eid] = x
n = len(traces)
assert all(len(a)==n for a in records.values())
stats={}
for name,rows in records.items():
    successes = [r for r in rows.values() if r["iron"]]
    stages = {k:sum(r[k] is not None for r in rows.values()) for k in ["pick","ore","adjacent"]}
    elapsed = [r["steps"]-r["ore"] for r in successes]
    stats[name] = dict(**stages, iron=len(successes), median_sight_to_mine=statistics.median(elapsed) if elapsed else None)
    print(name,stats[name])
if n!=60:
    print("partial",n)
    raise SystemExit
pairs = {}
for a,b in [("weighted","handoff"),("weighted","remember"),("memory","remember"),("memory","handoff"),("handoff","remember")]:
    p=paired_comparison(*[{eid:r["iron"] for eid,r in records[k].items()} for k in (a,b)])
    shared=[records[b][i]["steps"]-r["steps"] for i,r in records[a].items() if r["iron"] and records[b][i]["iron"]]
    p.update(shared=len(shared),median_steps_delta=statistics.median(shared) if shared else None)
    pairs[a+" -> "+b]=p
    print(a,b,p["b_only"],p["a_only"],p["mcnemar_p"])
diag={}
for success in [True,False]:
    data = [traces[i] for i,r in records["weighted"].items() if traces[i] and r["iron"]==success]
    diag[str(success)] = dict(n=len(data),maps_searching_again=sum(t["search"]>0 for t in data),
        maps_visible_no_route=sum(t["ore_no_route"]>0 for t in data),
        **{k:sum(t[k] for t in data) for k in ["post","search","visible","ore_no_route"]})
print(diag)
(out/"summary.json").write_text(json.dumps(dict(n=n,arms=stats,pairs=pairs,weighted=diag),indent=2))
with (out/"maps.csv").open("w",encoding="utf-8",newline="") as f:
    fields=["episode_id","arm","map_seed","env_seed","gen_seed","pick","ore","adjacent","iron","steps","forced","coverage"]
    w=csv.DictWriter(f,fields,extrasaction="ignore")
    w.writeheader()
    for eid in traces:
        for arm in arms:
            w.writerow(records[arm][eid])
