from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from joint_transfer import windows,unroll,refresh,setup,optimize,Replay,Recurrent,Policy
from clat.transfer import prev,one

def test_windows_resets_and_refresh():
    net=Recurrent(4,3,7)
    seq=[torch.randn(i,67) for i in [3,20,1]]
    live=[{'inputs':list(x)} for x in seq]+[{'h':None}]
    refresh(net,live)
    assert live[-1]['h'] is None
    h0=[];c0=[];expected=[]
    for s,x in zip(live,seq):
        h=c=torch.zeros(7)
        for t in x:
            h0.append(h);c0.append(c)
            h,c=net.cell(t,(h,c))
            expected.append(h)
        torch.testing.assert_close(h,s['h'][0])
        torch.testing.assert_close(c,s['h'][1])
    win=windows(torch.cat(seq),torch.stack(h0),torch.stack(c0),[3,20,1])
    assert win[1].sum(1).tolist()==[1,2,3]+list(range(1,17))+[16]*4+[1]
    torch.testing.assert_close(unroll(net.cell,win,torch.arange(24)),torch.stack(expected))

def test_joint_gradients_and_teacher_split():
    torch.set_num_threads(2)
    for mode in ('tune','error','qr'):
        torch.manual_seed(7)
        m=Recurrent(256,43)
        head=Policy(555,43)
        opt,params=setup(m,head,mode!='tune')
        x=torch.randn(4,9,256);a=torch.randint(43,(4,9));r=torch.randn(4,9)
        train=torch.tensor([True,True,True,False])
        r[-1]=float('nan')
        with torch.no_grad():
            h=c=torch.zeros(256)
            seg=[]
            for t,z in enumerate(m.inputs(x,prev(a))[0]):
                hn,cn=m.cell(z,(h,c))
                inp=torch.cat([x[0,t],one(prev(a)[0,t],43),hn])
                logits,v=head(inp)
                seg.append((inp,int(a[0,t]),float(logits.log_softmax(0)[a[0,t]]),float(v),float(r[0,t]),h,c))
                h,c=hn,cn
        initial={k:v.clone() for k,v in m.state_dict().items()}
        aux=Replay(m,(x,a,r,train),mode,0,torch.ones_like(r)) if mode!='tune' else None
        diff,loss=optimize(m,head,opt,params,[(seg,0.)],aux)
        assert diff<1e-5 and (loss is None)==(mode=='tune')
        assert not torch.equal(initial['cell.weight_hh'],m.cell.weight_hh)
        assert torch.equal(initial['enc.0.weight'],m.enc[0].weight)
        assert torch.equal(initial['predict.0.weight'],m.predict[0].weight)==(mode=='tune')
