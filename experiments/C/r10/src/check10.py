import tempfile, time
from pathlib import Path
import numpy as np
import torch
from gate10 import build, compile_gate


@torch.no_grad()
def check():
    torch.manual_seed(0)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    with np.load('/data/preview.npz') as d:
        raw = torch.from_numpy(d['images']).permute(0,3,1,2).float()/255
    x = torch.cat((raw[:96], (raw[96:120]+raw[120:144])*0.5, torch.rand_like(raw[:8])))
    gate = build()
    z, ix, hard = gate.route(x)
    print('exit sizes',len(x)-len(ix),len(ix)-len(hard),len(hard),'mean views',1+(len(ix)+4*len(hard))/len(x))
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        path = Path(tmp)/'model.ts'
        model = compile_gate(gate)
        model.save(str(path))
        print('MiB',round(path.stat().st_size/2**20,3))
        assert path.stat().st_size <= 300*2**20
        del model, gate
        model = torch.jit.load(str(path),map_location='cpu').eval()
        y = model(x)
        assert y.shape==(len(x),100) and y.dtype==torch.float32 and torch.isfinite(y).all()
        print('export error',float((z-y).abs().max()))
        torch.testing.assert_close(y,z,atol=5e-5,rtol=1e-5)
        branch = torch.zeros(len(x),dtype=torch.long)
        branch[ix]=1
        branch[hard]=2
        examples = [int(torch.nonzero(branch==k)[0,0]) for k in range(3) if (branch==k).any()]
        single = torch.cat([model(x[i:i+1]) for i in examples])
        print('single errors by exit',(single-y[examples]).abs().amax(1).tolist())
        torch.testing.assert_close(single,y[examples],atol=5e-5,rtol=1e-5)
        perm = torch.randperm(len(x))
        torch.testing.assert_close(model(x[perm]),y[perm],atol=5e-5,rtol=1e-5)
        r7 = torch.jit.load('runs/r7/model.ts',map_location='cpu').eval()
        ref = r7(x)
        if hard.numel():
            r9 = torch.jit.load('runs/r9/model.ts',map_location='cpu').eval()
            ref[hard] = (2*ref[hard]+r9(x[hard]))/3
            del r9
        print('R7 plus hard R9 reference error',float((ref-y).abs().max()))
        torch.testing.assert_close(y,ref,atol=5e-5,rtol=1e-5)
        r5 = torch.jit.load('runs/r5/model.ts',map_location='cpu').eval()
        r5(x)
        for name,m in [('R5',r5),('R7',r7),('R10',model)]:
            t=time.perf_counter()
            m(x)
            print(name,'mixed-preview ms/image',round((time.perf_counter()-t)*1000/len(x),3))


if __name__=='__main__':
    check()
