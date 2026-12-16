"""Paired iron-only PPO on frozen H-Net and pretrained LSTM representations."""
import json,time,sys
from pathlib import Path
import torch
from clat.transfer import Recurrent,Policy,one,advantages,ppo
from clat.env import GOALS,CraftaxAdapter,decode_observation,ACTION_IDS,CENTER
from clat.memdata import encode_view
from clat.explore import ExploredMap
from clat.prompts import student_prompt
from mem_train import encoder,encode,save

OUT=Path('transfer')
GOAL='collect_iron'

def schedule(seed):
    def read(name):return json.loads(Path('manifests/'+name+'.json').read_bytes())
    dev=[r for r in read('dev_large') if r['goal']==GOAL]
    assert len({r['map_seed'] for r in dev})==len(dev)==60
    blocked={r['map_seed'] for name in ['dataset','dev_large','final_eval','dev'] for r in read(name)}
    train=[dict(map_seed=i,env_seed=i+500000,gen_seed=i+1000000) for i in range(920000000+seed*100000,920060000+seed*100000)]
    assert not blocked.intersection(r['map_seed'] for r in train)
    return train,dev

def new(row):
    env=CraftaxAdapter(GOAL,row['map_seed'],row['env_seed'],max_steps=500,end_on_goal=True)
    return dict(row=row,env=env,h=None,p=-1,pick=False,ore=False,adjacent=False,n=0,history=ExploredMap(),
                gen=torch.Generator().manual_seed(row['gen_seed']))

@torch.no_grad()
def observe(enc,norm,mem,head,live):
    raw=encode(*enc,[student_prompt(s['env'].obs,GOALS[GOAL][0]) for s in live])
    x=(raw-norm['mean'][:256])/norm['std'][:256]
    p=torch.tensor([s['p'] for s in live],device=x.device)
    hc=tuple(torch.stack([s['h'][i] if s['h'] is not None else x.new_zeros(256) for s in live]) for i in range(2))
    h,c=mem.cell(mem.inputs(x,p),hc)
    inputs=torch.cat((x,one(p,43),h),-1)
    z,val=head(inputs)
    return inputs,h,c,z.cpu(),val.tolist()

def step(live,models,training,search=False):
    x,h,c,z,val=observe(*models,live)
    if not training:
        for i,s in enumerate(live):
            v=decode_observation(s['env'].obs)
            _,need,seen,_=encode_view(v,GOAL)
            s['pick'] |= v.pickaxe in ('stone','iron','diamond')
            s['ore'] |= s['pick'] and 'IRON' in seen
            row,col=CENTER
            s['adjacent'] |= s['pick'] and any(v.blocks[row+dr][col+dc]=='IRON' for dr,dc in ((0,1),(0,-1),(1,0),(-1,0)))
            if search:
                pos=s['env'].position()
                s['history'].update(pos,v)
                if need and need not in seen:
                    move=s['history'].first_step(pos,need,True,explore_if_blocked=True)
                    if move:z[i,ACTION_IDS[move]]+=2.
    lp=z.log_softmax(-1)
    for i,s in enumerate(live):
        a=int(torch.multinomial(lp[i].exp(),1,generator=s['gen']))
        result=s['env'].step(a)
        s.update(h=(h[i],c[i]),p=a,n=s['n']+1)
        yield x[i],a,float(lp[i,a]),val[i],float(result.reward_env)+float(result.goal_reached)

def evaluate(models,rows,path,search=False):
    records=[]
    for j in range(0,len(rows),30):
        live=[new(r) for r in rows[j:j+30]]
        while live:
            list(step(live,models,False,search))
            for s in live:
                if s['env'].done:
                    records.append(dict(**s['row'],pick=s['pick'],ore=s['ore'],adjacent=s['adjacent'],iron=bool(s['env'].goal_reached),steps=s['n']))
            live=[s for s in live if not s['env'].done]
    assert len(records)==len(rows)
    path.write_text(json.dumps(records))
    print(path.name,{k:sum(r[k] for r in records) for k in ('pick','ore','adjacent','iron','steps')},time.time(),flush=True)

def update(live,models,rows,opt,horizon=100):
    segments=[]
    active=[[] for _ in live]
    for _ in range(horizon):
        batch=list(step(live,models,True))
        for i,rec in enumerate(batch):
            active[i].append(rec)
            if live[i]['env'].done:
                segments.append((active[i],0.))
                active[i]=[]
                live[i]=new(next(rows))
    bootstrap=observe(*models,live)[-1]
    segments.extend((s,b) for s,b in zip(active,bootstrap) if s)
    obs,acts,old,adv,ret=[],[],[],[],[]
    for s,b in segments:
        x,a,lp,v,r=zip(*s)
        gae=advantages(r,v,bootstrap=b)
        obs.extend(x)
        acts.extend(a)
        old.extend(lp)
        adv.append(gae)
        ret.append(gae+torch.tensor(v))
    assert len(acts)==len(live)*horizon
    dev=obs[0].device
    ppo(models[-1],opt,torch.stack(obs),torch.tensor(acts,device=dev),torch.cat(adv).to(dev),
        torch.cat(ret).to(dev),torch.tensor(old,device=dev))

def run(enc,norm,seed):
    train,dev=schedule(seed)
    arms={}
    for mode in ('qr','random','error'):
        file=OUT/f'{mode}_{seed}.pt'
        while not file.exists():time.sleep(2)
        ck=torch.load(file,map_location='cuda',weights_only=True)
        assert (ck['mode'],ck['seed'])==(mode,seed)
        mem=Recurrent(256,43).cuda()
        mem.load_state_dict(ck['memory'])
        mem.requires_grad_(False).eval()
        head=Policy(555,43).cuda()
        head.load_state_dict(ck['policy'])
        rows=iter(train)
        arms[mode]=((enc,norm,mem,head),rows,[new(next(rows)) for _ in range(40)],torch.optim.Adam(head.parameters(),lr=.0001))
    for endpoint in (0,20000,40000,60000):
        for mode,(models,rows,live,opt) in arms.items():
            dest=OUT/f'{mode}_{seed}_{endpoint}'
            start=time.monotonic()
            torch.manual_seed(10000+seed+endpoint)
            if endpoint:
                for i in range(5):
                    update(live,models,rows,opt)
                    print(mode,seed,endpoint-20000+(i+1)*4000,round(time.monotonic()-start,1),flush=True)
            save(models[-1].state_dict(),dest.with_suffix('.pt'))
            evaluate(models,dev,dest.with_suffix('.json'))
            print('seconds',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    enc=encoder()
    norm=torch.load('results/norm.pt',map_location='cuda',weights_only=True)
    for seed in range(3):run(enc,norm,seed)
