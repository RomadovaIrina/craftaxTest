"""Paired iron dev evaluation of action heads, with and without active search."""
import json,sys,time
from pathlib import Path
import torch
from mem_train import OUT,ARMS,SEEDS,encoder,encode,Memory
from clat.env import GOALS,CraftaxAdapter,decode_observation,ACTION_IDS
from clat.memdata import encode_view
from clat.explore import ExploredMap
from clat.prompts import student_prompt

@torch.no_grad()
def play(model,tok,net,norm,rows,search,max_steps=500):
    goal="collect_iron"
    live=[]
    for r in rows:
        env=CraftaxAdapter(goal,r["map_seed"],r["env_seed"],max_steps=max_steps,end_on_goal=True)
        live.append(dict(row=r,env=env,map=ExploredMap(),prev=43,h=None,pick=False,ore=False,
                         bias=0,steps=[],gen=torch.Generator().manual_seed(r["gen_seed"])))
    while live:
        views=[decode_observation(s["env"].obs) for s in live]
        prompts=[student_prompt(s["env"].obs,GOALS[goal][0]) for s in live]
        raw=[encode_view(v,goal) for v in views]
        feat=encode(model,tok,prompts)
        x=torch.cat([feat,feat.new_tensor([a[0] for a in raw])],1)
        x=(x-norm["mean"])/norm["std"]
        prev=torch.tensor([s["prev"] for s in live],device=x.device)
        h=None if live[0]["h"] is None else torch.cat([s["h"] for s in live],1)
        z,m,h=net.states(x[:,None],prev[:,None],h)
        logits=net.actor(torch.cat([z,m],-1))[:,0].cpu()
        keep=[]
        for i,(s,v) in enumerate(zip(live,views)):
            env=s["env"]
            _,need,seen,_=raw[i]
            s["pick"] |= v.pickaxe in ("stone","iron","diamond")
            s["ore"] |= s["pick"] and "IRON" in seen
            if search:
                pos=env.position()
                s["map"].update(pos,v)
                if need and need not in seen:
                    move=s["map"].first_step(pos,need,True,explore_if_blocked=True)
                    if move:
                        logits[i,ACTION_IDS[move]]+=2.
                        s["bias"]+=1
            act=int(torch.multinomial(logits[i].softmax(0),1,generator=s["gen"]))
            res=env.step(act)
            s["steps"].append(act)
            s["prev"]=act
            if h is not None:s["h"]=h[:,i:i+1].contiguous()
            if env.done:
                yield dict(**s["row"],iron=bool(env.goal_reached),pick=s["pick"],ore=s["ore"],
                           steps=len(s["steps"]),actions=s["steps"],bias=s["bias"],end=res.terminated_by)
            else:keep.append(s)
        live=keep

def main():
    rows=[r for r in json.loads(Path("manifests/dev_large.json").read_bytes()) if r["goal"]=="collect_iron"]
    assert len(rows)==len({r["map_seed"] for r in rows})==60
    train=json.loads(Path("manifests/dataset.json").read_bytes())
    assert not {r["map_seed"] for r in train}&{r["map_seed"] for r in rows}
    model,tok=encoder()
    norm=torch.load(OUT/"norm.pt",map_location="cuda",weights_only=True)
    for seed in SEEDS:
        for search in (False,True):
            for arm in ("local","memup","random","gru"):
                data=torch.load(OUT/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True)
                net=Memory(norm["mean"].numel(),arm)
                net.load_state_dict(data["model"])
                net.cuda().eval()
                dest=OUT/f"{arm}_{seed}_search{int(search)}.jsonl"
                records=[json.loads(l) for l in dest.read_bytes().splitlines()] if dest.exists() else []
                done={r["episode_id"] for r in records}
                todo=[r for r in rows if r["episode_id"] not in done]
                start=time.monotonic()
                with dest.open("a") as f:
                    for j in range(0,len(todo),30):
                        for rec in play(model,tok,net,norm,todo[j:j+30],search):
                            print(json.dumps(rec),file=f,flush=True)
                            records.append(rec)
                assert len(records)==len({r["episode_id"] for r in records})==60
                print(dest.name,dict((k,sum(r[k] for r in records)) for k in ("pick","ore","iron","steps")),round(time.monotonic()-start,1),flush=True)
if __name__=="__main__":main()
