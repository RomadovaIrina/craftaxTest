"""Isolated H-Net / memory experiment. Run in an empty experiment directory."""
import sys,json,gzip,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
from torch.nn.utils.rnn import pad_sequence
from clat.memup import Memory,detector,validation
from clat.sft import load_checkpoint,require_student_prompt
from clat.generate import prompt_ids
from clat.ppo import pad_batch

OUT=Path("results")
ARMS=("local","gru","random","memup")
SEEDS=(0,1,2)

def save(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)

def encoder():
    model,tok,blob=load_checkpoint("frozen.pt","cuda")
    assert blob["arch"]=="hnet" and require_student_prompt(blob,"frozen.pt")=="student-v3"
    return model.eval().requires_grad_(False),tok

@torch.inference_mode()
def encode(model,tok,prompts):
    seq=[prompt_ids(tok,s) for s in prompts]
    assert max(map(len,seq))<=model.n_ctx
    ids,mask=pad_batch(seq,tok.pad_id)
    h=model(ids.cuda(),mask.cuda())["hidden"]
    v=h[torch.arange(len(seq),device="cuda"),mask.sum(1).cuda()-1]
    return v

def features():
    with gzip.open("trainval.gz") as source:
        eps=[json.loads(line) for line in source]
    assert len({e["row"]["map_seed"] for e in eps})==900
    assert {e["row"]["split"] for e in eps}=={"train","val"}
    prompts=[p for e in eps for p in e["p"]]
    model,tok=encoder()
    start=time.monotonic()
    hidden=[]
    for i in range(0,len(prompts),32):
        hidden.append(encode(model,tok,prompts[i:i+32]).cpu())
        if i%3200==0:print("HNet prompts",i+len(hidden[-1]),len(prompts),round(time.monotonic()-start,1),flush=True)
    h=torch.cat(hidden)
    assert torch.isfinite(h).all()
    z=torch.tensor([v for e in eps for v in e["z"]])
    sizes=[len(e["a"]) for e in eps]
    train=torch.tensor([e["row"]["split"]=="train" for e in eps])
    assert train.sum()==800
    x=torch.cat([h,z],1)
    fit=x[train.repeat_interleave(torch.tensor(sizes))]
    mean,std=fit.mean(0),fit.std(0).clamp_min(.1)
    x=pad_sequence(((x-mean)/std).split(sizes),batch_first=True)
    a=pad_sequence([torch.tensor(e["a"]) for e in eps],batch_first=True,padding_value=-1)
    y=pad_sequence([torch.tensor(e["y"],dtype=torch.float32) for e in eps],batch_first=True,padding_value=-1)
    for i,n in enumerate(sizes):y[i,max(0,n-16):]=-1
    save(dict(mean=mean,std=std),OUT/"norm.pt")
    save((x,a,y,train),Path("features.pt"))

def train():
    x,a,y,mask=[t.cuda() for t in torch.load("features.pt",map_location="cpu",weights_only=True)]
    torch.manual_seed(812)
    score=detector(x,y,mask)
    ids=torch.where(mask)[0]
    valid=x[~mask],a[~mask],y[~mask]
    for seed in SEEDS:
        for arm in ARMS:
            dest=OUT/f"{arm}_{seed}.pt"
            if dest.exists():continue
            torch.manual_seed(seed)
            net=Memory(x.shape[-1],arm).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            rng=torch.Generator().manual_seed(seed)
            best=float("inf")
            for epoch in range(1,16):
                net.train()
                for ix in ids[torch.randperm(len(ids),generator=rng).cuda()].split(32):
                    n=int((a[ix]>=0).sum(1).max())
                    loss,ce,aux=net.objective(x[ix,:n],a[ix,:n],y[ix,:n],score[ix,:n])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                stats=validation(net.eval(),*valid)
                print(json.dumps(dict(seed=seed,arm=arm,epoch=epoch,**stats)),flush=True)
                if stats["action_ce"]<best:
                    best=stats["action_ce"]
                    save(dict(model=net.state_dict(),epoch=epoch,stats=stats),dest.with_suffix(".best"))
            dest.with_suffix(".best").replace(dest)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    if not Path("features.pt").exists(): features()
    torch.cuda.empty_cache()
    train()
