import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_transfer import fit
from craft_transfer import schedule
from clat.transfer import prev, one

def test_freeze_matching_and_causality():
    torch.set_num_threads(2)
    torch.manual_seed(2)
    x=torch.randn(6,5,8)
    a=torch.randint(0,43,(6,5))
    a[0,-2:]=-1
    r=torch.randn(6,5)*(a>=0)
    train=torch.arange(6)<4
    for mode in ('qr','random','error'):
        m,h,v=fit((x,a,r,train),mode,0,1,1,3)
        assert not any(p.requires_grad for p in m.parameters())
        assert len(v)==1
        z=m.trace(x,a)
        b=a.clone()
        b[:,2:]=1
        assert torch.equal(z[:,:3],m.trace(x,b)[:,:3])
        assert one(prev(a),43)[:,0].sum()==0
        assert h(torch.cat((x,one(prev(a),43),z),-1))[0].shape==(6,5,43)

def test_separate_maps():
    t0,d0=schedule(0)
    t1,d1=schedule(1)
    assert d0==d1 and len(d0)==60
    assert not {r['map_seed'] for r in t0}&{r['map_seed'] for r in t1}

def test_eval_preserves_lstm_cell(monkeypatch):
    import craft_transfer as ct
    from types import SimpleNamespace
    view=SimpleNamespace(pickaxe='stone',blocks=[['IRON']*11 for _ in range(9)])
    monkeypatch.setattr(ct,'decode_observation',lambda obs:view)
    monkeypatch.setattr(ct,'encode_view',lambda *args:(None,None,{'IRON'},None))
    monkeypatch.setattr(ct,'observe',lambda *args:(
        torch.zeros(1,555),torch.zeros(1,256),torch.ones(1,256),torch.zeros(1,43),[0.]))
    env=SimpleNamespace(obs=None,step=lambda a:SimpleNamespace(reward_env=0.,goal_reached=False))
    s=dict(env=env,pick=False,ore=False,adjacent=False,n=0,gen=torch.Generator())
    list(ct.step([s],(),False))
    assert s['adjacent'] and s['ore'] and s['h'][1].sum()==256
