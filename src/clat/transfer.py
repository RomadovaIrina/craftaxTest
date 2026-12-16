"""Matched r=1 MemUP and a small frozen-representation PPO controller."""
import torch
from torch import nn
import torch.nn.functional as F

def maze(n,length,seed,device):
    g=torch.Generator(device=device).manual_seed(seed)
    def rand(k,*shape):
        return torch.randint(k,shape,device=device,generator=g)
    t=length+10
    l=rand(11,n)+length
    x=torch.zeros(n,t,3,device=device)
    i=torch.arange(n,device=device)
    x[:,0,0]=2*rand(2,n)-1
    x[i,l-1,1]=1
    x[:,:,2]=2*rand(2,n,t)-1
    a=rand(2,n,t)
    r=torch.zeros_like(x[:,:,0])
    r[i,l-1]=torch.where((x[:,0,0]>0)==a[i,l-1],4.,-3.)
    return x,a,r,l

def mode_indices(scores,n,mode):
    t=torch.arange(scores.size(1),device=scores.device)
    limit=n[:,None]-1
    current=torch.minimum(t,limit)
    if mode=='current':return current
    if mode=='random':return current+((limit-current+1)*torch.rand_like(scores)).long()
    masked=scores.masked_fill(t>limit,-torch.inf)
    if mode=='error':
        return torch.minimum(limit,scores.size(1)-1-masked.flip(1).cummax(1).indices.flip(1))
    assert mode=='qr'
    # Sample from the softmax restricted to each remaining suffix.
    c=masked.double().softmax(-1).cumsum(-1)
    left=F.pad(c[:,:-1],(1,0))
    u=left+torch.rand_like(c)*(c[:,-1:]-left)
    return torch.searchsorted(c,u,right=True).maximum(current).minimum(limit)

def one(a,k):
    return (a[...,None]==torch.arange(k,device=a.device)).float()

def prev(a):
    return F.pad(a[:,:-1],(1,0),value=-1)

class Recurrent(nn.Module):
    def __init__(self,d,k,h=256):
        super().__init__()
        self.k=k
        self.enc=nn.Sequential(nn.Linear(d,64),nn.ReLU())
        self.cell=nn.LSTMCell(64+k+int(k==2),h)
        self.question=nn.Sequential(nn.Linear(d,64),nn.ReLU())
        self.q=nn.Linear(64+k,h)
        self.predict=nn.Sequential(nn.Linear(2*h,2*h),nn.ReLU(),nn.Linear(2*h,1))
    def inputs(self,x,p):
        z=torch.cat((self.enc(x),one(p,self.k)),-1)
        # Previous reward is zero throughout nonterminal LNR.
        return F.pad(z,(0,1)) if self.k==2 else z
    def trace(self,x,a,r=None,cut=True):
        z=self.inputs(x,prev(a))
        b,t=z.shape[:2]
        h=c=z.new_zeros(b,self.cell.hidden_size)
        states=[]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not cut):
            for v in z.unbind(1):
                states.append((h,c))
                h,c=self.cell(v,(h,c))
        if not cut or not torch.is_grad_enabled():
            return torch.stack([s[0] for s in states[1:]]+[h],1)
        init=tuple(torch.stack(s,1).flatten(0,1) for s in zip(*states))
        return self.cell(z.flatten(0,1),init)[0].view(b,t,-1)
    def forward(self,h,x,a):
        q=self.q(torch.cat((self.question(x),one(a,self.k)),-1))
        return self.predict(torch.cat((h,q),-1)).squeeze(-1)

def qloss(z,y):
    delta=y[:,None,:]-z[:,:,None]
    u=delta.abs()
    tau=(torch.arange(z.size(1),device=z.device)+.5)/z.size(1)
    return ((tau[None,:,None]-(delta<0).float()).abs()*torch.where(u<1,.5*u.square(),u-.5)).mean()

def discounted(r,gamma):
    y=r.clone()
    for i in reversed(range(y.size(1)-1)):y[:,i]+=gamma*y[:,i+1]
    return y

def advantages(r,v,gamma=.99,lam=.95,bootstrap=0.):
    out=[]
    acc=0.
    for ri,vi in zip(reversed(r),reversed(v),strict=True):
        acc=ri+gamma*bootstrap-vi+gamma*lam*acc
        bootstrap=vi
        out.append(acc)
    return torch.tensor(out[::-1])

class Policy(nn.Module):
    def __init__(self,d,k):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(d,256),nn.Tanh(),nn.Linear(256,k))
        self.critic=nn.Sequential(nn.Linear(d,256),nn.Tanh(),nn.Linear(256,1))
    def forward(self,x):
        return self.actor(x),self.critic(x).squeeze(-1)

def ppo(net,opt,x,a,adv,ret,old=None):
    if old is None:
        with torch.no_grad():old=net(x)[0].log_softmax(-1).gather(1,a[:,None]).flatten()
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    for _ in range(3):
        for i in torch.randperm(len(a),device=x.device).split(512):
            z,v=net(x[i])
            lp=z.log_softmax(-1)
            ratio=(lp.gather(1,a[i,None]).flatten()-old[i]).exp()
            loss=-torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i]).mean()
            loss=loss+.5*F.mse_loss(v,ret[i])+.005*(lp.exp()*lp).sum(-1).mean()
            if not torch.isfinite(loss):raise FloatingPointError('PPO')
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5)
            opt.step()
