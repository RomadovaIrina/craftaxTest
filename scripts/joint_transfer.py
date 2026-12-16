"""Paired recurrent PPO for Craftax. H-Net and the input projection stay frozen."""
import copy,json,time,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from clat.transfer import Recurrent,Policy,advantages,prev,mode_indices,discounted
from craft_transfer import new,schedule,step,observe,evaluate,encoder,save,OUT
from fit_transfer import data,qr_scores

DEST=Path("joint")
ALPHA=.1
WINDOW=16

def windows(x,h,c,lengths,width=WINDOW):
    # For every sample, replay up to width observations, never crossing a reset.
    idx=torch.arange(len(x),device=x.device)
    starts=torch.tensor(lengths,device=x.device)
    first=(starts.cumsum(0)-starts).repeat_interleave(starts,output_size=len(x))
    j=idx[:,None]+torch.arange(1-width,1,device=x.device)
    valid=j>=first[:,None]
    left=j[:,0].maximum(first)
    return x[j.maximum(first[:,None])],valid,h[left],c[left]

def unroll(cell,win,i):
    xx,valid,h,c=(v[i] for v in win)
    for x,mask in zip(xx.unbind(1),valid.unbind(1)):
        hn,cn=cell(x,(h,c))
        h=torch.where(mask[:,None],hn,h)
        c=torch.where(mask[:,None],cn,c)
    return h

def setup(mem,head,joint):
    mem.requires_grad_(False)
    mem.cell.requires_grad_(True)
    if joint:
        for module in (mem.question,mem.q,mem.predict):module.requires_grad_(True)
    pars=[*head.parameters(),*(p for p in mem.parameters() if p.requires_grad)]
    return torch.optim.Adam(pars,lr=.0001),pars

class Replay:
    # Teacher labels are discounted environment rewards, never PPO rewards or dev labels.
    def __init__(self,mem,dataset,mode,seed,scores):
        self.ema=copy.deepcopy(mem).requires_grad_(False)
        x,a,r,train=dataset
        self.x,self.a,self.y=x[train],a[train],discounted(r[train],.99)
        self.scores=scores[train] if mode=='qr' else None
        self.mode=mode
        self.gen=torch.Generator(device=x.device).manual_seed(7401+seed)
    @torch.no_grad()
    def sample(self):
        ids=torch.randint(len(self.a),(64,),generator=self.gen,device=self.x.device)
        a=self.a[ids]
        n=(a>=0).sum(1)
        t=int(n.max())
        x,a,y=self.x[ids,:t],a[:,:t],self.y[ids,:t]
        inputs=self.ema.inputs(x,prev(a))
        h=c=x.new_zeros(len(ids),self.ema.cell.hidden_size)
        states=[]
        for xx in inputs.unbind(1):
            states.append((h,c))
            h,c=self.ema.cell(xx,(h,c))
        hh,cc=[torch.stack(z,1) for z in zip(*states)]
        if self.mode=='error':
            after=torch.cat((hh[:,1:],h[:,None]),1)
            score=(self.ema(after,x,a)-y).square()
        else:score=self.scores[ids,:t]
        q=mode_indices(score,n,self.mode)
        b,v=torch.where(a>=0)
        return inputs,hh,cc,x,a,y,b,v,q[b,v]
    def loss(self,mem,buf,size):
        inp,h,c,x,a,y,b,v,q=buf
        i=torch.randint(len(b),(size,),device=x.device,generator=self.gen)
        b,v,q=b[i],v[i],q[i]
        # Single-step truncation for MemUP, with the EMA state as detached context.
        z=mem.cell(inp[b,v],(h[b,v],c[b,v]))[0]
        return sum(F.mse_loss(mem(z,x[b,j],a[b,j]),y[b,j]) for j in (v,q))/2
    @torch.no_grad()
    def track(self,mem):
        for p,w in zip(self.ema.parameters(),mem.parameters()):p.lerp_(w,.005)

def optimize(mem,head,opt,params,segments,aux):
    obs,acts,old,adv,ret,h,c,lengths=[],[],[],[],[],[],[],[]
    for s,b in segments:
        x,a,lp,v,r,h0,c0=zip(*s)
        gae=advantages(r,v,bootstrap=b)
        obs.extend(x); acts.extend(a); old.extend(lp)
        adv.append(gae); ret.append(gae+torch.tensor(v))
        h.extend(h0); c.extend(c0); lengths.append(len(s))
    dev=obs[0].device
    obs=torch.stack(obs)
    acts,old=torch.tensor(acts,device=dev),torch.tensor(old,device=dev)
    adv,ret=torch.cat(adv).to(dev),torch.cat(ret).to(dev)
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    with torch.no_grad():
        x=torch.cat((mem.enc(obs[:,:256]),obs[:,256:299]),1)
        win=windows(x,torch.stack(h),torch.stack(c),lengths)
        replay=unroll(mem.cell,win,torch.arange(len(x),device=dev))
        diff=float((replay-obs[:,299:]).abs().max())
        if not diff<.001:raise RuntimeError(('recurrent state mismatch',diff))
        # Isolate random draws for auxiliary selection from PPO permutations.
        with torch.random.fork_rng(devices=[dev] if dev.type=='cuda' else []):
            if aux:
                seed=int(torch.randint(2**30,(1,),generator=aux.gen,device=dev))
                torch.manual_seed(seed)
                buf=aux.sample()
    losses=[]
    for _ in range(3):
        for i in torch.randperm(len(acts),device=dev).split(512):
            z,v=head(torch.cat((obs[i,:299],unroll(mem.cell,win,i)),1))
            lp=z.log_softmax(-1)
            ratio=(lp.gather(1,acts[i,None]).flatten()-old[i]).exp()
            loss=-torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i]).mean()
            loss=loss+.5*F.mse_loss(v,ret[i])+.005*(lp.exp()*lp).sum(-1).mean()
            if aux:
                extra=aux.loss(mem,buf,len(i))
                losses.append(extra.detach())
                loss=loss+ALPHA*extra
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True)
            opt.step()
            if aux:aux.track(mem)
    return diff,float(torch.stack(losses).mean()) if losses else None

@torch.no_grad()
def refresh(mem,live):
    # Rebuild live state from the episode start after parameters change.
    seq=[s['inputs'] for s in live if s.get('inputs')]
    if not seq:return
    x=torch.nn.utils.rnn.pad_sequence([torch.stack(v) for v in seq],batch_first=True)
    lengths=torch.tensor(list(map(len,seq)),device=x.device)
    h=c=x.new_zeros(len(seq),mem.cell.hidden_size)
    for t,xx in enumerate(x.unbind(1)):
        hn,cn=mem.cell(xx,(h,c))
        mask=(t<lengths)[:,None]
        h=torch.where(mask,hn,h)
        c=torch.where(mask,cn,c)
    for s,hh,cc in zip((s for s in live if s.get('inputs')),h,c,strict=True):s['h']=(hh,cc)

def update(live,models,rows,opt,params,aux):
    mem,head=models[-2:]
    segments=[]
    active=[[] for _ in live]
    zero=next(mem.parameters()).new_zeros(256)
    for _ in range(100):
        before=[s['h'] if s['h'] is not None else (zero,zero) for s in live]
        batch=list(step(live,models,True))
        x=torch.stack([r[0] for r in batch])
        inputs=torch.cat((mem.enc(x[:,:256]),x[:,256:299]),1)
        for i,rec in enumerate(batch):
            live[i].setdefault('inputs',[]).append(inputs[i])
            active[i].append((*rec,*before[i]))
            if live[i]['env'].done:
                segments.append((active[i],0.))
                active[i]=[]
                live[i]=new(next(rows))
    bootstrap=observe(*models,live)[-1]
    segments.extend((s,b) for s,b in zip(active,bootstrap) if s)
    assert sum(len(s) for s,b in segments)==4000
    stats=optimize(mem,head,opt,params,segments,aux)
    refresh(mem,live)
    return stats

def pair(enc,norm,dataset,mode,seed,smoke=False):
    train,dev=schedule(seed)
    base=OUT/f'{mode}_{seed}.pt'
    ck=torch.load(base,map_location='cuda',weights_only=True)
    assert (ck['mode'],ck['seed'])==(mode,seed)
    digest=hashlib.sha256(base.read_bytes()).hexdigest()
    if not smoke:
        for key,w in torch.load(OUT/f'{mode}_{seed}_0.pt',map_location='cuda',weights_only=True).items():
            assert torch.equal(ck['policy'][key],w)
        start=json.loads((OUT/f'{mode}_{seed}_0.json').read_text())
        assert {r['episode_id'] for r in start}=={r['episode_id'] for r in dev} and len(start)==60
    torch.manual_seed(seed+600)
    scores=qr_scores(*dataset,43) if mode=='qr' else None
    arms={}
    for arm in ('tune','joint'):
        mem=Recurrent(256,43).cuda()
        mem.load_state_dict(ck['memory'])
        head=Policy(555,43).cuda()
        head.load_state_dict(ck['policy'])
        opt,params=setup(mem,head,arm=='joint')
        aux=Replay(mem,dataset,mode,seed,scores) if arm=='joint' else None
        rows=iter(train)
        arms[arm]=((enc,norm,mem,head),rows,[new(next(rows)) for _ in range(40)],opt,params,aux)
    for endpoint in ((4000,) if smoke else (20000,40000,60000)):
        for arm,(models,rows,live,opt,params,aux) in arms.items():
            dest=DEST/f'{mode}_{seed}_{arm}_{endpoint}'
            begin=time.monotonic()
            torch.manual_seed(10000+seed+endpoint)
            for i in range(1 if smoke else 5):
                diff,loss=update(live,models,rows,opt,params,aux)
                print(mode,seed,arm,4000 if smoke else endpoint-20000+(i+1)*4000,'diff',diff,'aux',loss,round(time.monotonic()-begin,1),flush=True)
            mem,head=models[-2:]
            assert not torch.equal(mem.cell.weight_hh,ck['memory']['cell.weight_hh'])
            if smoke:continue
            save(dict(init_sha256=digest,arm=arm,mode=mode,seed=seed,steps=endpoint,
                      alpha=ALPHA if aux else 0.,window=WINDOW,memory=mem.state_dict(),
                      policy=head.state_dict()),dest.with_suffix('.pt'))
            evaluate(models,dev,dest.with_suffix('.json'))
            print('seconds',round(time.monotonic()-begin,1),flush=True)

if __name__=='__main__':
    import sys
    enc=encoder()
    norm=torch.load('results/norm.pt',map_location='cuda',weights_only=True)
    dataset=data('cuda')
    if '--smoke' in sys.argv:
        pair(enc,norm,dataset,'error',0,True)
    else:
        DEST.mkdir(exist_ok=True)
        for seed in range(3):
            for mode in ('error','qr'):pair(enc,norm,dataset,mode,seed)
