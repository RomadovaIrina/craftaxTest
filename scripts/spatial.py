"""Frozen GPT-2, iron dev only. Split a trajectory only when actions differ."""
import copy
import hashlib
import json
import time
from collections import defaultdict, Counter
from pathlib import Path
import torch
from clat.env import GOALS, CENTER, ACTION_IDS, CraftaxAdapter, decode_observation
from clat.explore import ExploredMap, MOVES
from clat.iron import MINING_PICKAXES, GOAL, REFERENCE_GOAL
from clat.evaluate import load_policy
from clat.generate import generate_batch_slot
from clat.prompts import parse_response, executed_action, student_prompt

ARMS = ("subgoal", "visible", "last8", "memory", "frontier", "both", "weighted")
OUT = Path("spatial")
CKPT = Path("runs/v8/gpt2.pt")
SHA = "59b4758ba66198003907a7c68c493e1a525db235d5d58b0ef299a51af053d494"
DELTA = dict(MOVES)


def navigate(arm, hist, recent, view, pos):
    """The frontier-only ablation masks ore identity outside the current view."""
    if arm == "subgoal" or view.pickaxe not in MINING_PICKAXES:
        return None
    r,c = CENTER
    if any(view.blocks[r+dr][c+dc] == "IRON" for dr,dc in DELTA.values()):
        return None
    grid = hist
    if arm in ("last8", "visible", "frontier"):
        grid = ExploredMap()
        if arm == "frontier":
            grid.floor = hist.floor
            grid.cells = {k: ("OBSTACLE" if b == "IRON" else b) for k,b in hist.cells.items()}
        for p,v in (recent if arm == "last8" else [(pos,view)]):
            grid.update(p,v)
    if arm in ("frontier","both","weighted"):
        move = grid.first_step(pos,"IRON",weighted=arm=="weighted",explore_if_blocked=True)
    else:
        targets = [k for k,b in grid.cells.items() if b=="IRON"]
        move = grid.step_towards(pos,targets) if targets else None
    if move is None:
        return None
    dr,dc = DELTA[move]
    if any((e.row,e.col)==(r+dr,c+dc) for e in view.creatures):
        return None
    return ACTION_IDS[move]


def fork(s):
    # JAX state arrays are immutable; the adapter updates the achievement vector in place.
    env=copy.copy(s["env"])
    env.unlocked=env.unlocked.copy()
    grid=copy.copy(s["grid"])
    grid.cells=grid.cells.copy()
    return dict(s,env=env,grid=grid,visited=s["visited"].copy(),actions=s["actions"].copy())


def observe(s):
    env=s["env"]
    pos=env.position()
    v=decode_observation(env.obs)
    s["grid"].update(pos,v)
    s["recent"]=(s["recent"]+[(pos,v)])[-8:]
    s["visited"].add(pos)
    if v.pickaxe in MINING_PICKAXES:
        s.setdefault("pick",env.t)
        if any("IRON" in row for row in v.blocks):
            s.setdefault("ore",env.t)
        r,c=CENTER
        if any(v.blocks[r+dr][c+dc]=="IRON" for dr,dc in DELTA.values()):
            s.setdefault("adjacent",env.t)
    choices={k:navigate(k,s["grid"],s["recent"],v,pos) for k in s["arms"]}
    return choices


def model_moves(live, choices, policy, tok, gen):
    need=[i for i,x in enumerate(choices) if None in x.values()]
    moves={}
    for j in range(0,len(need),48):
        ix=need[j:j+48]
        prompts=[]
        rng=[]
        for i in ix:
            s=live[i]
            goal=GOAL if "pick" in s else REFERENCE_GOAL
            prompts.append(student_prompt(s["env"].obs,GOALS[goal][0]))
            # Equal random streams by map and absolute tick, even after forced moves.
            rng.append(torch.Generator().manual_seed(int(s["row"]["gen_seed"])+(s["env"].t<<32)+(s["env"].t*1000003)))
        out=generate_batch_slot(policy,tok,prompts,lambda i,l,f:(1.,torch.zeros_like(l)),rng,**gen)
        for i,g in zip(ix,out):
            moves[i]=executed_action(parse_response(g.text))[0]
    return moves


def advance(s,choices,model_move):
    groups=defaultdict(list)
    for k,a in choices.items():
        groups[model_move if a is None else a].append(k)
    for a,arms in groups.items():
        t=fork(s) if len(groups)>1 else s
        t["arms"]=arms
        t["forced"]={k:s["forced"][k]+int(choices[k] is not None) for k in arms}
        t["actions"].append(a)
        result=t["env"].step(a)
        if "MAKE_STONE_PICKAXE" in result.new_achievements:
            t.setdefault("pick",t["env"].t)
        yield t


def finish(s):
    e=s["env"]
    assert e.done
    for arm in s["arms"]:
        yield dict(**s["row"],arm=arm,pick=s.get("pick"),ore=s.get("ore"),adjacent=s.get("adjacent"),
                   iron=bool(e.goal_reached),steps=e.t,coverage=len(s["grid"].cells),
                   unique_positions=len(s["visited"]),forced=s["forced"][arm],actions=s["actions"])


def report(records,n):
    groups={k:{r["episode_id"]:r for r in records if r["arm"]==k} for k in ARMS}
    assert len(records)==len(ARMS)*n and all(len(g)==n for g in groups.values())
    for i,base in groups["subgoal"].items():
        for g in groups.values():
            r=g[i]
            assert all(r[k]==base[k] for k in ("map_seed","env_seed","gen_seed","pick"))
            cut=base["pick"]
            assert r["actions"][:cut]==base["actions"][:cut]
    stats={}
    for arm,g in groups.items():
        stats[arm]={k:sum(r[k] is not None for r in g.values()) for k in ("pick","ore","adjacent")}
        stats[arm].update(iron=sum(r["iron"] for r in g.values()),
                          mean_coverage=sum(r["coverage"] for r in g.values())/n,
                          forced=sum(r["forced"] for r in g.values()))
    pairs={}
    for a,b in (("subgoal","visible"),("visible","last8"),("visible","memory"),("last8","memory"),
                ("visible","frontier"),("frontier","both"),("memory","both"),("both","weighted")):
        x,y=({i for i,r in groups[k].items() if r["iron"]} for k in (a,b))
        pairs[a+" -> "+b]=dict(gained=len(y-x),lost=len(x-y),both=len(x&y))
    return dict(n=n,arms=stats,pairs=pairs)

@torch.inference_mode()
def run(smoke=False):
    import sys
    cfg=json.loads(Path("configs/eval_dev_large.json").read_bytes())
    all_rows=json.loads(Path(cfg["manifest"]).read_bytes())
    rows=[r for r in all_rows if r["goal"]==GOAL]
    assert len(rows)==len({r["map_seed"] for r in rows})==60 and all(r["split"]=="dev" for r in rows)
    assert hashlib.sha256(CKPT.read_bytes()).hexdigest()==SHA
    policy,tok,blob=load_policy(CKPT,"cuda")
    assert blob["arch"]=="gpt2"
    assert not any(m.training for m in policy.modules())
    if smoke:
        rows=rows[:2]
    else:
        OUT.mkdir(exist_ok=False)
        (OUT/"config.json").write_text(json.dumps(dict(cfg=cfg,sha=SHA,arms=ARMS,rows=rows,
            prompt="student-v3",seed_stride=2**32+1000003),indent=2))
    t0=time.monotonic()
    live=[]
    for row in rows:
        env=CraftaxAdapter(GOAL,row["map_seed"],row["env_seed"],**cfg["protocol"])
        live.append(dict(row=row,env=env,grid=ExploredMap(),recent=[],visited=set(),actions=[],
                         arms=list(ARMS),forced=dict.fromkeys(ARMS,0)))
    records=[]
    tick=0
    while live:
        choices=[observe(s) for s in live]
        moves=model_moves(live,choices,policy,tok,cfg["gen"])
        ongoing=[]
        for i,s in enumerate(live):
            for branch in advance(s,choices[i],moves.get(i)):
                if not branch["env"].done:
                    ongoing.append(branch)
                    continue
                batch=list(finish(branch))
                records.extend(batch)
                if not smoke:
                    with (OUT/"episodes.jsonl").open("a") as f:
                        for x in batch:
                            print(json.dumps(x),file=f)
        live=ongoing
        tick+=1
        if tick==1 or tick%10==0 or not live:
            print("tick",tick,"live",len(live),"model",len(moves),"finished",len(records),
                  "iron",dict(Counter(r["arm"] for r in records if r["iron"])),
                  "seconds",round(time.monotonic()-t0,1),flush=True)
        if smoke and tick==2:
            print("smoke OK")
            return
    summary=report(records,len(rows))
    print(json.dumps(summary,indent=2))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    import sys
    run("--smoke" in sys.argv)
