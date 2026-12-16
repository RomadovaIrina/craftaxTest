"""Spatial switching before the stone pickaxe, with a matched iron-only reference."""
from spatial_switch import Policy, start, observe_once, OUT as SOURCE, BASE, SHA, STRIDE
from spatial import navigate, advance, finish, GOAL, REFERENCE_GOAL, DELTA
from clat.env import ACTION_IDS, CENTER
from clat.rules import _stage
from pathlib import Path
import argparse, json, time, tarfile, torch

OUT=Path("runs/early_switch")
ARMS={"iron":(), "tree":("TREE",), "stone":("STONE",), "both":("TREE","STONE")}


def guide(grid, pos, v, target, seen):
    """Stop frontier search at first sight for this resource request."""
    r,c=CENTER
    if any(v.blocks[r+dr][c+dc]==target for dr,dc in DELTA.values()):
        return None
    if seen:
        cells=[xy for xy,b in grid.cells.items() if b==target]
        move=grid.step_towards(pos,cells) if cells else None
    else:
        move=grid.first_step(pos,target,weighted=target in ("STONE","IRON"),explore_if_blocked=True)
    if not move:
        return None
    dr,dc=DELTA[move]
    if any((e.row,e.col)==(r+dr,c+dc) for e in v.creatures):
        return None
    return ACTION_IDS[move]


def decisions(s,pos,v):
    if "pick" in s:
        rule="memory" if "ore" in s else "weighted"
        move=navigate(rule,s["grid"],s["recent"],v,pos)
        return "IRON",dict.fromkeys(s["arms"],move)
    need,lit=_stage(v,REFERENCE_GOAL,s["grid"])
    if need!=s.get("need"):
        s["seen"]=False
    s["need"]=need
    s["seen"]=s.get("seen",False) or lit
    move=None
    if any(need in ARMS[a] for a in s["arms"]):
        move=guide(s["grid"],pos,v,need,s["seen"])
    return need,{k:move if need in ARMS[k] else None for k in s["arms"]}


def reference(row):
    d=json.loads((SOURCE/(row["episode_id"]+".json")).read_bytes())
    ref=next(x for x in d["results"] if x["arm"]=="remember")
    assert all(ref[k]==row[k] for k in ("episode_id","map_seed","env_seed","gen_seed","goal"))
    return ref


def play(row,policy):
    ref=reference(row)
    s=start(row)
    s.update(arms=list(ARMS),forced=dict.fromkeys(ARMS,0),events={},interventions={a:[] for a in ARMS})
    stack=[s]
    result={}
    while stack:
        b=stack.pop()
        env=b["env"]
        if env.done:
            for x in finish(b):
                a=x["arm"]
                x.update(events=b["events"],overrides=b["interventions"][a])
                if a=="iron":
                    for k in ("steps","iron","pick","ore","adjacent","actions","forced","coverage"):
                        assert x[k]==ref[k],(row["episode_id"],k)
                result[a]=x
            continue
        pos,v=observe_once(b)
        need,choices=decisions(b,pos,v)
        act=None
        if "iron" in choices:
            # While prefixes coincide the teacher-independent GPT-2 action is already recorded.
            act=ref["actions"][env.t]
            assert choices["iron"] in (None,act)
        elif None in choices.values():
            act=policy(b,GOAL if "pick" in b else REFERENCE_GOAL)
        for child in advance(b,choices,act):
            ev=b["events"].copy()
            for item in child["env"].unlocked_achievements():
                ev.setdefault(item,child["env"].t)
            child["events"]=ev
            child["interventions"]={k:b["interventions"][k]+(
                [[child["env"].t-1,need]] if need!="IRON" and choices[k] is not None else [])
                for k in child["arms"]}
            stack.append(child)
    assert set(result)==set(ARMS)
    return result


@torch.inference_mode()
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument("--shard",type=int,default=0)
    ap.add_argument("--parts",type=int,default=1)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--reverse",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(exist_ok=True)
    rows=[r for r in json.loads(Path("manifests/dev_large.json").read_bytes()) if r["goal"]==GOAL]
    with tarfile.open(BASE) as f:
        cfg=json.load(f.extractfile("spatial/config.json"))
    assert cfg["rows"]==rows and len(rows)==60 and cfg["sha"]==SHA and cfg["seed_stride"]==STRIDE
    policy=Policy()
    t=time.monotonic()
    subset=rows[args.shard::args.parts]
    for row in (reversed(subset) if args.reverse else subset):
        path=OUT/(row["episode_id"]+".json")
        if path.exists():continue
        if args.reverse and row["episode_id"] in (OUT/f"worker{args.shard}.log").read_text():
            break
        print("start",row["episode_id"],flush=True)
        result=play(row,policy)
        tmp=path.with_suffix(".rev.tmp" if args.reverse else ".tmp")
        tmp.write_text(json.dumps(result),encoding="utf-8")
        if args.reverse and row["episode_id"] in (OUT/f"worker{args.shard}.log").read_text():
            tmp.unlink()
            break
        tmp.replace(path)
        print("done",row["episode_id"],policy.calls,round(time.monotonic()-t,1),
              {a:(r["pick"],r["iron"]) for a,r in result.items()},flush=True)
    print("complete")

if __name__=="__main__":run()
