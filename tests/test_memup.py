import torch
from clat.memup import Memory,queries,validation
from clat.memdata import labels

def test_top_two_future():
    y=torch.full((1,25,2),-1.)
    y[:,[2,7,9,10,19]]=1
    p=torch.arange(25.).view(1,25,1).expand_as(y)
    i,mask=queries(y,p,False)
    assert i[0,0].tolist()==[19,10] and mask[0,0].all()
    assert not mask[0,13:].any()

def test_causal_actions():
    torch.set_num_threads(2)
    x=torch.randn(4,40,11)
    a=torch.randint(0,43,(4,40))
    for arm in ['local','gru','random','memup']:
        net=Memory(11,arm)
        z,h,_=net.states(x,a)
        f=x.clone()
        f[:,10:]=999
        assert torch.allclose(net.states(f,a)[1][:,:10],h[:,:10])
        y=torch.randint(-1,2,(4,40,2)).float()
        net.objective(x,a,y,torch.rand_like(y))[0].backward()
        assert validation(net,x,a,y)['future_bce']>0

def test_future_queries():
    seq=[([], 'IRON', set(), 1),([],None,{'IRON'},2),([],None,set(),1)]
    assert labels(seq,2)[0]==[1,1]
    assert labels(seq,2)[-1]==[-1,-1]
