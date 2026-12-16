import tempfile
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from se20 import MEAN, compile_net
from gate7 import compile_pair, load_ema, reference


def predict(model, x, batch=64):
    return torch.cat([model(v) for v in x.split(batch)])


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    with np.load('/data/preview.npz', allow_pickle=False) as data:
        raw = torch.from_numpy(data['images']).permute(0,3,1,2).float()/255
        y = torch.from_numpy(data['labels']).long()
    x = F.pad(raw,(4,4,4,4),mode='reflect')[:,:,1:33,6:38].clone()
    x[:,:,6:26,6:26] = torch.tensor(MEAN).view(1,3,1,1)
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        p = Path(tmp)/'model.ts'
        torch.jit.save(compile_pair(), str(p))
        print('MiB',round(p.stat().st_size/2**20,2),flush=True)
        assert p.stat().st_size <= 300*2**20
        model = torch.jit.load(str(p),map_location='cpu').eval()
    views = []
    for r in (5,6):
        net = compile_net(load_ema(r),False)
        views.extend([predict(net,x),predict(net,x.flip(3))])
        del net
    a,af,b,bf = views
    ref,second,fourth = reference(*views)
    parent = (a+af)*0.5
    full = (a+af+b+bf)*0.25
    actual = predict(model,x)
    assert actual.shape == (len(x),100) and actual.dtype == torch.float32 and torch.isfinite(actual).all()
    print('stressed preview exits',int((~second).sum()),int((second&~fourth).sum()),int(fourth.sum()),'maxdiff',float((actual-ref).abs().max()))
    torch.testing.assert_close(actual,ref,atol=2e-4,rtol=2e-4)
    ids = torch.cat([torch.nonzero(m).flatten()[:3] for m in (~second,second&~fourth,fourth)])
    single = predict(model,x[ids],1)
    mixed = model(x[ids.flip(0)]).flip(0)
    print('single vs mixed',float((single-mixed).abs().max()))
    torch.testing.assert_close(single,mixed,atol=2e-4,rtol=2e-4)
    for name,z in [('r5tta',parent),('full',full),('gated',actual)]:
        c = z.argmax(1)==y
        base = parent.argmax(1)==y
        print(name,'correct',int(c.sum()),'W/L',int((c&~base).sum()),int((~c&base).sum()),'nll',round(float(F.cross_entropy(z,y)),5))
    mix = raw[:256].clone()
    mix[::2] = x[:256:2]
    base_model = torch.jit.load('runs/r5/model.ts',map_location='cpu').eval()
    for name,m in [('r5tta',base_model),('gated',model)]:
        m(mix[:32])
        t = time.perf_counter()
        z = predict(m,mix)
        elapsed = time.perf_counter()-t
        print('mixed preview',name,'ms/img',round(elapsed*1000/len(mix),3),'s/10k',round(elapsed*10000/len(mix),1),flush=True)

if __name__ == '__main__':
    main()
