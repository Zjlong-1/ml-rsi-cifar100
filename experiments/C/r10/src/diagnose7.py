import time
import numpy as np
import torch
import torch.nn.functional as F
from se34 import make_net
from se20 import MEAN,compile_net

torch.set_num_threads(4)
torch.manual_seed(0)
@torch.inference_mode()
def main():
    with np.load('/data/preview.npz',allow_pickle=False) as data:
        raw=torch.from_numpy(data['images']).permute(0,3,1,2).float()/255
        y=torch.from_numpy(data['labels']).long()
    # Deliberately stressed preview images are only a debugging proxy.
    x=F.pad(raw,(4,4,4,4),mode='reflect')[:,:,1:33,6:38].clone()
    x[:,:,6:26,6:26]=torch.tensor(MEAN).view(1,3,1,1)
    logits={}
    for r in (5,6):
        state=torch.load(f'runs/r{r}/ema.pt',map_location='cpu',weights_only=True)
        print('R',r,'state',list(state)[:4],flush=True)
        if '0.0.weight' not in state:
            state=next(v for v in state.values() if isinstance(v,dict) and '0.0.weight' in v)
        net=make_net().eval()
        net.load_state_dict(state,strict=True)
        model=compile_net(net,False)
        ref=torch.jit.load(f'runs/r{r}/model.ts',map_location='cpu').eval()
        a=raw[:7]
        z=(model(a)+model(a.flip(3)))*0.5
        expected=ref(a)
        torch.testing.assert_close(z,expected,atol=1e-4,rtol=1e-4)
        torch.testing.assert_close(model(a[:1]),model(a)[:1],atol=1e-4,rtol=1e-4)
        print('export_diff',float((z-expected).abs().max()),flush=True)
        del ref,state
        for view,batch in [('orig',64),('flip',16 if r==5 else 32)]:
            inp=x if view=='orig' else x.flip(3)
            model(inp[:batch])
            t=time.perf_counter()
            out=torch.cat([model(b) for b in inp.split(batch)])
            elapsed=time.perf_counter()-t
            assert out.shape==(len(y),100) and torch.isfinite(out).all()
            logits[r,view]=out
            print('timing',r,view,batch,round(1000*elapsed/len(y),3),'ms/image',flush=True)
        del net,model
    orig=logits[5,'orig']
    m5=(orig+logits[5,'flip'])/2
    m6=(logits[6,'orig']+logits[6,'flip'])/2
    both=(m5+m6)/2
    conf=orig.softmax(1).amax(1)
    q=torch.quantile(conf,torch.tensor([.22,.4]))
    print('stressed preview only',len(y),'confidence quantiles',q.tolist())
    for name,z in [('r5orig',orig),('r5tta',m5),('r6tta',m6),('mean_tta',both)]:
        print(name,'correct',int((z.argmax(1)==y).sum()),'nll',round(F.cross_entropy(z,y).item(),5))
    def paired(name,candidate,parent):
        c=candidate.argmax(1)==y
        p=parent.argmax(1)==y
        result=[]
        for mask in [torch.ones_like(c),conf<=q[0],(conf>q[0])&(conf<=q[1]),conf>q[1]]:
            result.append((int(mask.sum()),int((mask&c&~p).sum()),int((mask&~c&p).sum())))
        print(name,'(N,W,L) all / bottom22 / next18 / top60',result)
    paired('r5tta vs orig',m5,orig)
    paired('r6tta vs r5tta',m6,m5)
    paired('mean vs r5tta',both,m5)
    paired('mean vs orig',both,orig)
    print('confidence bands on stressed preview only: N, r5tta vs orig W/L, mean vs r5tta W/L, mean vs orig W/L')
    a,b,c=[v.argmax(1).eq(y) for v in (orig,m5,both)]
    edges=[0.,.5,.7,.8,.9,.95,.99,1.01]
    for lo,hi in zip(edges,edges[1:]):
        mask=(conf>=lo)&(conf<hi)
        counts=[(int((mask&u&~v).sum()),int((mask&~u&v).sum())) for u,v in [(b,a),(c,b),(c,a)]]
        print(lo,hi,int(mask.sum()),counts)

if __name__=='__main__': main()
