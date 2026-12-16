"""Craftax only. Pretrain matched frozen memories and warm-start action heads."""
import copy, gzip, json, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from clat.transfer import Recurrent, Policy, mode_indices, qloss, discounted, one, prev

def data(device):
    x,a,_,train=torch.load('features.pt',map_location='cpu',weights_only=True)
    with gzip.open('runs/memup/replica/rewards.gz') as f: rows=json.load(f)
    manifest={r['episode_id']:r for r in json.loads(Path('manifests/dataset.json').read_bytes())}
    assert len(rows)==len(a)==900 and train.sum()==800 and x.size(-1)==285
    assert len({row['map_seed'] for row,_,_ in rows})==900
    r=torch.zeros_like(a,dtype=torch.float)
    for i,(row,acts,rew) in enumerate(rows):
        assert manifest[row['episode_id']]==row and row['split'] in ('train','val')
        assert bool(train[i])==(row['split']=='train')
        assert acts==a[i][a[i]>=0].tolist() and len(acts)==len(rew)
        r[i,:len(acts)]=torch.tensor(rew)
    return tuple(v.to(device) for v in (x[:,:,:256].contiguous(),a,r,train))

def qr_scores(x,a,r,train,k,updates=1500):
    # Offline QR-DQN detector on current observation. Never read validation.
    bins=32
    net=nn.Sequential(nn.Linear(x.size(-1),256),nn.ReLU(),nn.Linear(256,k*bins)).to(x.device)
    target=copy.deepcopy(net).requires_grad_(False)
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    b,t=torch.where(train[:,None] & (a>=0))
    j=torch.arange(512,device=x.device)
    for step in range(updates):
        ix=torch.randint(len(b),(512,),device=x.device)
        u,v=b[ix],t[ix]
        w=(v+1).clamp_max(a.size(1)-1)
        z=net(x[u,v]).view(-1,k,bins)[j,a[u,v]]
        with torch.no_grad():
            future=target(x[u,w]).view(-1,k,bins)
            best=future.mean(-1).argmax(-1)
            y=r[u,v,None]+.99*((w>v)&(a[u,w]>=0))[:,None]*future[j,best]
        loss=qloss(z,y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if (step+1)%100==0:target.load_state_dict(net.state_dict())
    with torch.no_grad():
        scores=torch.zeros_like(r)
        for i in torch.arange(len(t),device=x.device).split(2048):
            z=net(x[b[i],t[i]]).view(-1,k,bins)
            scores[b[i],t[i]]=z[torch.arange(len(i),device=x.device),a[b[i],t[i]]].std(-1)
        assert torch.isfinite(scores).all()
        return scores

def fit(dataset,mode,seed,epochs=12,bc_epochs=10,updates=1500):
    x,a,r,train=dataset
    dev=x.device
    k=43
    n=(a>=0).sum(1)
    ret=discounted(r,.99)
    torch.manual_seed(seed+600)
    scores=qr_scores(x,a,r,train,k,updates) if mode=='qr' else torch.zeros_like(r)
    torch.manual_seed(seed)
    net=Recurrent(x.size(-1),k).to(dev)
    ema=copy.deepcopy(net).requires_grad_(False)
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    ids=torch.where(train)[0]
    gen=torch.Generator().manual_seed(seed+83)
    best=float('inf')
    hist=[]
    for epoch in range(epochs):
        for batch in ids[torch.randperm(len(ids),generator=gen)].split(32):
            t=int(n[batch].max())
            xx,aa,yy=x[batch,:t],a[batch,:t],ret[batch,:t]
            with torch.no_grad():
                s=(ema(ema.trace(xx,aa),xx,aa)-yy).square() if mode=='error' else scores[batch,:t]
                future=mode_indices(s,n[batch],mode)
            h=net.trace(xx,aa)
            b,v=torch.where(aa>=0)
            q=future[b,v]
            loss=sum(F.mse_loss(net(h[b,v],xx[b,j],aa[b,j]),yy[b,j]) for j in (v,q))/2
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for p,w in zip(ema.parameters(),net.parameters()):p.lerp_(w,.005)
        with torch.no_grad():
            vx,va=x[~train],a[~train]
            pred=net(net.trace(vx,va),vx,va)
            val=float(F.mse_loss(pred[va>=0],ret[~train][va>=0]))
            hist.append(val)
            if val<best:
                best,state=val,copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    net.eval().requires_grad_(False)
    with torch.no_grad():
        hidden=torch.cat([net.trace(x[i],a[i]) for i in ids.split(64)])
        mask=a[ids]>=0
        inputs=torch.cat((x[ids][mask],one(prev(a[ids])[mask],k),hidden[mask]),-1)
        acts=a[ids][mask]
    torch.manual_seed(seed+100)
    head=Policy(inputs.size(1),k).to(dev)
    opt=torch.optim.Adam(head.actor.parameters(),lr=.001)
    for _ in range(bc_epochs):
        for i in torch.randperm(len(acts),device=dev).split(512):
            loss=F.cross_entropy(head.actor(inputs[i]),acts[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net,head,hist

if __name__=='__main__':
    from mem_train import save
    out=Path('transfer')
    out.mkdir(exist_ok=True)
    dataset=data('cuda')
    for seed in range(3):
        for mode in ('qr','random','error'):
            path=out/f'{mode}_{seed}.pt'
            if path.exists():continue
            start=time.monotonic()
            net,head,hist=fit(dataset,mode,seed)
            save(dict(memory=net.state_dict(),policy=head.state_dict(),val=hist,mode=mode,seed=seed),path)
            print(path,hist,'seconds',round(time.monotonic()-start,1),flush=True)
