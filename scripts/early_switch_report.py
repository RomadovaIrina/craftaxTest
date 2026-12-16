"""Join only complete matched episodes. Do not select by success."""
import json, csv, statistics
from pathlib import Path
from clat.metrics import paired_comparison

out=Path("runs/early_switch")
arms=["iron","tree","stone","both"]
manifest={r["episode_id"]:r for r in json.loads(Path("manifests/dev_large.json").read_bytes()) if r["goal"]=="collect_iron"}
groups={a:{} for a in arms}
for path in sorted(out.glob("devL-*.json")):
    eid=path.stem
    row=manifest[eid]
    cases=json.loads(path.read_bytes())
    assert set(cases)==set(arms)
    ref=next(r for r in json.loads((Path("runs/spatial_switch")/path.name).read_bytes())["results"] if r["arm"]=="remember")
    assert cases["iron"]["actions"]==ref["actions"]
    for a,r in cases.items():
        assert r["arm"]==a and all(r[k]==row[k] for k in ("episode_id","map_seed","env_seed","gen_seed","goal"))
        assert r["steps"]==len(r["actions"])<=500
        assert r["events"].get("MAKE_STONE_PICKAXE")==r["pick"]
        assert bool(r["events"].get("COLLECT_IRON"))==r["iron"]
        assert not r["iron"] or r["pick"]<=r["ore"]<=r["adjacent"]<r["steps"]
        assert all((a=="both" or resource.lower()==a) and t<(r["pick"] or 501) for t,resource in r["overrides"])
        if not r["overrides"]:assert r["actions"]==ref["actions"]
        groups[a][eid]=r
n=len(groups["iron"])
stats={}
for a,g in groups.items():
    rs=list(g.values())
    stats[a]={k:sum(r[k] is not None for r in rs) for k in ["pick","ore","adjacent"]}
    stats[a].update(iron=sum(r["iron"] for r in rs),changed=sum(r["actions"]!=groups["iron"][eid]["actions"] for eid,r in g.items()),
        median_pick=statistics.median([r["pick"] for r in rs if r["pick"] is not None] or [None]),
        median_mine=statistics.median([r["steps"] for r in rs if r["iron"]] or [None]))
    for event in ("COLLECT_WOOD","PLACE_TABLE","MAKE_WOOD_PICKAXE","COLLECT_STONE"):
        stats[a][event]=sum(event in r["events"] for r in rs)
    print(n,a,stats[a])
if n!=60:raise SystemExit
assert stats["iron"]["pick"]==32 and stats["iron"]["iron"]==30
pairs={}
for a,b in [("iron","tree"),("iron","stone"),("iron","both"),("tree","both"),("stone","both")]:
    for k in ["pick","iron"]:
        p=paired_comparison(*[{eid:bool(r[k]) for eid,r in groups[x].items()} for x in (a,b)])
        delta=[(r["steps"]-groups[a][eid]["steps"] if k=="iron" else r["pick"]-groups[a][eid]["pick"])
               for eid,r in groups[b].items() if r[k] and groups[a][eid][k]]
        p.update(shared=len(delta),median_steps_delta=statistics.median(delta) if delta else None)
        pairs[a+" -> "+b+" / "+k]=p
        print(a,b,k,p["b_only"],p["a_only"],p["mcnemar_p"])
with (out/"maps.csv").open("w",encoding="utf-8",newline="") as f:
    fields=["episode_id","arm","map_seed","env_seed","gen_seed","pick","ore","adjacent","iron","steps","forced","coverage","tree_moves","stone_moves"]
    w=csv.DictWriter(f,fields,extrasaction="ignore")
    w.writeheader()
    for eid in manifest:
        for a in arms:
            r=groups[a][eid]
            w.writerow(dict(r,tree_moves=sum(k=="TREE" for t,k in r["overrides"]),stone_moves=sum(k=="STONE" for t,k in r["overrides"])))
(out/"summary.json").write_text(json.dumps(dict(n=n,arms=stats,pairs=pairs),indent=2))
