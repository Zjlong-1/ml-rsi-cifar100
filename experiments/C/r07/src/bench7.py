"""Preview-only CPU deployment benchmark for round 7."""
import io
import time
import statistics
import numpy as np
import torch
from se34 import make_net
from se20 import compile_net

@torch.inference_mode()
def main():
    print('torch',torch.__version__,'default_threads',torch.get_num_threads(),flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    with np.load('/data/preview.npz',allow_pickle=False) as d:
        x=torch.from_numpy(d['images']).permute(0,3,1,2).float().div_(255).contiguous()
    state=torch.load('runs/r5/ema.pt',map_location='cpu',weights_only=True)['state_dict']
    ref=torch.jit.load('runs/r5/model.ts',map_location='cpu').eval()
    expected=ref(x[:11])
    del ref
    for name,fmt in [('nchw',torch.contiguous_format),('channels_last',torch.channels_last)]:
        net=make_net().eval()
        net.load_state_dict(state,strict=True)
        net=net.to(memory_format=fmt)
        compiled=compile_net(net,False)
        if hasattr(compiled,'training'):
            compiled=torch.jit.freeze(compiled.eval())
        buf=io.BytesIO()
        torch.jit.save(compiled,buf)
        size=buf.tell()
        buf.seek(0)
        model=torch.jit.load(buf,map_location='cpu').eval()
        del net,compiled,buf
        def predict(a):
            return model(a.contiguous(memory_format=fmt))
        a=x[:11]
        out=(predict(a)+predict(a.flip(3)))*0.5
        single=predict(a[:1])
        batch=predict(a)[:1]
        print(name,'MiB',round(size/2**20,2),'export_diff',float((out-expected).abs().max()),'batch_diff',float((single-batch).abs().max()),'BN_ops',str(model.inlined_graph).count('aten::batch_norm'),flush=True)
        torch.testing.assert_close(out,expected,atol=2e-4,rtol=1e-4)
        torch.testing.assert_close(single,batch,atol=2e-4,rtol=1e-4)
        for bs in (64,16):
            predict(x[:bs])
            times=[]
            for j in range(3):
                t=time.perf_counter()
                z=torch.cat([predict(b) for b in x[j*128:(j+1)*128].split(bs)])
                times.append((time.perf_counter()-t)*1000/128)
                assert z.shape==(128,100) and torch.isfinite(z).all()
            print(name,'batch',bs,'ms/image',list(map(lambda v:round(v,3),times)),'median',round(statistics.median(times),3),flush=True)
        del model

if __name__=='__main__':
    main()
