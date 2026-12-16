import torch
from clat.transfer import Recurrent, mode_indices, qloss, Policy, ppo, maze, discounted, advantages

def test_maze_cue():
    x,a,r,l=maze(64,100,2,'cpu')
    assert l.min()>=100 and l.max()<=110
    i=torch.arange(64)
    assert (x[:,1:,0]==0).all() and (x[i,l-1,1]==1).all()
    assert torch.equal((x[:,0,0]>0)==a[i,l-1],r[i,l-1]>0)
    assert (r.abs().sum(1)==r[i,l-1].abs()).all()

def test_lag_and_padding():
    scores=torch.tensor([[0.,2.,1.,999.],[3.,5.,4.,1.]])
    n=torch.tensor([3,4])
    assert mode_indices(scores,n,"error").tolist()==[[1,1,2,2],[1,1,2,3]]
    for mode in ("random","qr","current"):
        ix=mode_indices(scores,n,mode)
        assert (ix<n[:,None]).all()
        assert (ix>=torch.minimum(torch.arange(4),n[:,None]-1)).all()

def test_cut_gradient():
    m=Recurrent(3,2,16)
    x=torch.randn(2,7,3,requires_grad=True)
    a=torch.zeros(2,7,dtype=torch.long)
    r=torch.zeros(2,7)
    h=m.trace(x,a,r,cut=True)
    assert torch.allclose(h,m.trace(x,a,r,cut=False),atol=1e-5)
    h[:,4].sum().backward()
    assert x.grad[:,:4].abs().sum()==0 and x.grad[:,4].abs().sum()>0

def test_q_and_gae():
    z=torch.randn(8,16,requires_grad=True)
    qloss(z,torch.randn_like(z)).backward()
    assert torch.isfinite(z.grad).all()
    r=torch.tensor([[1.,2.,0.]])
    assert torch.equal(discounted(r,.5),torch.tensor([[2.,2.,0.]]))
    assert torch.equal(advantages([1,2],[0,0],.5,1),torch.tensor([2.,2.]))

def test_ppo_changes_head():
    net=Policy(12,2)
    x=torch.randn(35,12)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    a=torch.randint(2,(35,))
    before=net(x)[0].detach()
    ppo(net,opt,x,a,torch.randn(35),torch.randn(35))
    assert not torch.equal(before,net(x)[0])
