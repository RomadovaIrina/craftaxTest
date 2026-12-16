"""Frozen encoder plus causal GRU. Query labels enter the auxiliary loss only."""
import torch
from torch import nn
import torch.nn.functional as F

def masked_bce(logits,y):
    mask=y>=0
    return (F.binary_cross_entropy_with_logits(logits,y.clamp_min(0),reduction="none")*mask).sum()/mask.sum().clamp_min(1)

def detector(x,y,train):
    # The folds are whole maps. Never rank training queries by an in-sample fit.
    result=torch.zeros_like(y)
    for fold in (0,1):
        ids=torch.arange(len(train),device=x.device)
        fit=train & (ids%2!=fold)
        test=train & (ids%2==fold)
        net=nn.Sequential(nn.Linear(x.size(-1),64),nn.SiLU(),nn.Linear(64,2)).to(x.device)
        opt=torch.optim.AdamW(net.parameters(),lr=.004)
        z=x[fit]; labels=y[fit]
        for _ in range(25):
            loss=masked_bce(net(z),labels)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            p=net(x[test]).sigmoid().clamp(.00001,.99999)
            result[test]=-p*p.log()-(1-p)*(1-p).log()
    return result

def queries(y,priority,uniform):
    # Two distinct future positions per prefix. Mask missing labels and offsets outside episode.
    b,t,_=y.shape
    valid=y>=0
    score=(priority*valid).sum(-1)/valid.sum(-1).clamp_min(1)
    if uniform: score=torch.rand_like(score)
    score=score.masked_fill(~valid.any(-1),-1)
    window=F.pad(score,(0,64),value=-1).unfold(1,65,1)[:,:,7:]
    vals,offset=window.topk(2,dim=-1)
    index=offset+7+torch.arange(t,device=y.device)[None,:,None]
    return index.clamp_max(t-1), vals>=0

class Memory(nn.Module):
    def __init__(self,width,arm):
        super().__init__()
        self.arm=arm
        self.local=nn.Sequential(nn.Linear(width,128),nn.SiLU())
        self.gru=nn.GRU(128+44,64,batch_first=True)
        self.actor=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,43))
        self.predict=nn.Sequential(nn.Linear(192,64),nn.SiLU(),nn.Linear(64,2))

    def states(self,x,prev,h=None):
        z=self.local(x)
        inp=torch.cat([z,F.one_hot(prev,44).float()],-1)
        if self.arm=="local":
            return z,z.new_zeros((*z.shape[:-1],64)),None
        m,h=self.gru(inp,h)
        return z,m,h

    def objective(self,x,a,y,priority):
        prev=F.pad(a[:,:-1],(1,0),value=43).clamp_min(0)
        z,m,_=self.states(x,prev)
        ce=F.cross_entropy(self.actor(torch.cat([z,m],-1)).transpose(1,2),a,ignore_index=-1)
        if self.arm in ("random","memup"):
            idx,ok=queries(y,priority,self.arm=="random")
            batch=torch.arange(x.size(0),device=x.device)[:,None,None]
            pair=torch.cat([z[batch,idx],m.unsqueeze(2).expand(-1,-1,2,-1)],-1)
            target=y[batch,idx].masked_fill(~ok[...,None],-1)
            aux=masked_bce(self.predict(pair),target)
        else:
            aux=masked_bce(self.predict(torch.cat([z,m],-1)),y)
        return ce+.4*aux,ce,aux

@torch.no_grad()
def validation(model,x,a,y):
    prev=F.pad(a[:,:-1],(1,0),value=43).clamp_min(0)
    z,m,_=model.states(x,prev)
    pred=model.actor(torch.cat([z,m],-1))
    ce=F.cross_entropy(pred.transpose(1,2),a,ignore_index=-1)
    acc=((pred.argmax(-1)==a)&(a>=0)).sum()/(a>=0).sum()
    # Same fixed 16-step lag, all eligible positions, no top-k selection on validation.
    def probe(state):
        pair=torch.cat([z[:,16:],state[:,:-16]],-1)
        return float(masked_bce(model.predict(pair),y[:,16:]))
    return dict(action_ce=float(ce),acc=float(acc),future_bce=probe(m),shuffled_bce=probe(m.roll(1,0)))
