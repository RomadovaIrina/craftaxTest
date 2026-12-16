"""Iron dev counterfactuals using identical logged actions up to the first post-pick sighting."""
import os
os.environ["CLAT_STUDENT_PROMPT"]="student-v3"
os.environ["JAX_PLATFORMS"]="cpu"
import json, tarfile, hashlib, time
from pathlib import Path
import torch
from clat.generate import _sample_rows, prompt_ids, STOP_SEQ, generate_batch_slot
from clat.slot import action_tails, choose, ACTION_OPEN, score_actions
from clat.env import CraftaxAdapter, GOALS, CENTER, decode_observation
from clat.explore import ExploredMap
from clat.prompts import parse_response, executed_action, student_prompt
from spatial import CKPT, SHA, GOAL, load_policy, navigate, observe, advance, finish

BASE=Path("runs/memup/replica/second/spatial_results.tgz")
OUT=Path("runs/spatial_switch")
MODES=("handoff","remember")
STRIDE=2**32+1000003


def scores(model, out, ids, lengths):
    # All 43 names share the prompt and the generated rationale.
    past=[tuple(x.expand(len(ids),-1,-1,-1) for x in kv) for kv in out["past"]]
    result=model(ids[:,:-1],past=past)
    logits=torch.cat((out["logits"][:,-1:].expand(len(ids),-1,-1),result["logits"]),1)
    lp=logits.float().log_softmax(-1).gather(-1,ids[:,:,None]).squeeze(-1)
    return (lp*(torch.arange(ids.size(1))<lengths[:,None])).sum(1).log_softmax(-1)


class Policy:
    def __init__(self):
        assert hashlib.sha256(CKPT.read_bytes()).hexdigest()==SHA
        self.model,self.tok,blob=load_policy(CKPT,"cpu")
        assert blob["arch"]=="gpt2"
        self.tails=action_tails(self.tok)
        self.lengths=torch.tensor(list(map(len,self.tails)))
        self.ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(t) for t in self.tails],batch_first=True)
        self.calls=0

    def __call__(self,s,goal=GOAL):
        env=s["env"]
        return self.from_obs(env.obs,goal,int(s["row"]["gen_seed"])+STRIDE*env.t)

    def from_obs(self,obs,goal,seed):
        rng=torch.Generator().manual_seed(seed)
        p=prompt_ids(self.tok,student_prompt(obs,GOALS[goal][0]))
        out=self.model(torch.tensor([p]),use_cache=True)
        buf=b""
        tokens=[]
        clean=True
        for _ in range(1024):
            if len(p)+len(tokens)>=self.model.cfg.n_ctx:break
            t=int(_sample_rows(out["logits"][:,-1].float().log_softmax(-1),[rng])[0])
            tokens.append(t)
            if t==self.tok.eos_id:break
            buf+=self.tok.token_bytes[t]
            if STOP_SEQ in buf or len(buf)>=1024 or len(p)+len(tokens)>=self.model.cfg.n_ctx:break
            out=self.model(torch.tensor([[t]]),past=out["past"],use_cache=True)
            if clean and ACTION_OPEN in buf:
                clean=buf.endswith(ACTION_OPEN) and len(p)+len(tokens)+self.ids.shape[1]<=self.model.cfg.n_ctx
                if clean:
                    l=scores(self.model,out,self.ids,self.lengths)
                    a,_=choose(l,1.,torch.zeros_like(l),rng)
                    for k in self.tails[a]:
                        buf+=self.tok.token_bytes[k]
                        if STOP_SEQ in buf or len(buf)>=1024:break
                    break
        if self.calls<2:
            ref=generate_batch_slot(self.model,self.tok,[p],lambda i,l,f:(1.,torch.zeros_like(l)),
                                    [torch.Generator().manual_seed(seed)])[0]
            assert ref.response_bytes==buf, (ref.response_bytes,buf)
            print("reference matched",self.calls,flush=True)
        self.calls+=1
        return executed_action(parse_response(buf.decode("utf-8","replace")))[0]


def start(row):
    e=CraftaxAdapter(GOAL,row["map_seed"],row["env_seed"],max_steps=500,end_on_goal=True)
    return dict(row=row,env=e,grid=ExploredMap(),recent=[],visited=set(),actions=[],arms=list(MODES),
                forced=dict.fromkeys(MODES,0))


def observe_once(s):
    # Keep controller-independent observations and counters.
    arms=s["arms"]
    s["arms"]=[]
    observe(s)
    s["arms"]=arms
    return s["recent"][-1]


def play(row,base,policy):
    if base["pick"] is None:
        assert base["ore"] is None and not base["iron"] and base["forced"]==0
        return [dict(base,arm=k) for k in MODES],{}
    s=start(row)
    trace=dict(post=0,search=0,blocked=0,visible=0,ore_no_route=0)
    snapshot=None
    for t,act in enumerate(base["actions"]):
        pos,v=observe_once(s)
        a=navigate("weighted",s["grid"],s["recent"],v,pos)
        assert a is None or act==a
        if "ore" in s:
            if snapshot is None:
                from spatial import fork
                snapshot=fork(s)
            trace["post"]+=1
            targets=[x for x,b in s["grid"].cells.items() if b=="IRON"]
            near=any(abs(r-pos[0])+abs(c-pos[1])==1 for r,c in targets)
            route=near or bool(s["grid"].step_towards(pos,targets))
            lit=any("IRON" in r for r in v.blocks)
            trace["visible"]+=lit
            trace["ore_no_route"]+=int(lit and not route)
            trace["search"]+=int(a is not None and not route)
        s=next(advance(s,dict.fromkeys(MODES,a),act))
    replay=next(finish(s))
    for k in ("pick","ore","adjacent","iron","steps","coverage","forced"):
        assert replay[k]==base[k],(row["episode_id"],k,replay[k],base[k])
    assert snapshot is not None
    results=[]
    stack=[snapshot]
    while stack:
        b=stack.pop()
        if b["env"].done:
            results.extend(finish(b))
            continue
        if len(b["actions"])==base["ore"]:
            pos,v=b["recent"][-1]
        else:
            pos,v=observe_once(b)
        choices={k:None if k=="handoff" else navigate("memory",b["grid"],b["recent"],v,pos) for k in b["arms"]}
        m=policy(b) if None in choices.values() else None
        stack.extend(advance(b,choices,m))
    return results,trace


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    with tarfile.open(BASE) as f:
        cfg=json.load(f.extractfile("spatial/config.json"))
        data={(r["episode_id"],r["arm"]):r for r in map(json.loads,f.extractfile("spatial/episodes.jsonl"))}
    assert cfg["sha"]==SHA and cfg["seed_stride"]==STRIDE and len(data)==420
    rows=[r for r in json.loads(Path("manifests/dev_large.json").read_bytes()) if r["goal"]==GOAL]
    assert cfg["rows"]==rows and len(rows)==60
    policy=Policy()
    start_time=time.monotonic()
    for i,row in enumerate(rows):
        eid=row["episode_id"]
        path=OUT/(eid+".json")
        if path.exists():continue
        base=data[eid,"weighted"]
        results,trace=play(row,base,policy)
        assert {r["arm"] for r in results}==set(MODES)
        for r in results:
            assert r["ore"]==base["ore"] and r["actions"][:r["ore"]]==base["actions"][:r["ore"]]
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(results=results,weighted_trace=trace)))
        tmp.replace(path)
        print(i+1, eid,policy.calls,round(time.monotonic()-start_time,1),flush=True)
    print("complete")

if __name__=="__main__":run()
