import time
import numpy as np
import torch
from torch import nn
from se20 import Deploy, compile_net
from se34_fast import make_net

@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    x = torch.from_numpy(np.load('/data/preview.npz')['images'][:128]).permute(0,3,1,2).float().div_(255).contiguous()
    net = make_net().eval().to(memory_format=torch.channels_last)
    macs = []
    shapes = []
    def count(m, args, y):
        macs.append(y.numel() * m.weight[0].numel())
    hooks = [m.register_forward_hook(count) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    z = x[:1].contiguous(memory_format=torch.channels_last)
    for i, layer in enumerate(net):
        z = layer(z)
        if i in (1,4,8,14,17): shapes.append(tuple(z.shape[1:]))
    for h in hooks: h.remove()
    print('shapes',shapes,'params',sum(p.numel() for p in net.parameters()),'MACs',sum(macs),flush=True)
    assert shapes == [(64,16,16),(64,16,16),(128,8,8),(256,4,4),(512,4,4)]
    ref = Deploy(net, True).eval()(x[:8])
    fast = compile_net(net, True)
    y = fast(x[:8])
    single = fast(x[:1])
    print('dtype', y.dtype, 'finite',bool(y.isfinite().all()),'trace_delta',(ref-y).abs().max().item(),'batch_delta',(single-y[:1]).abs().max().item(),flush=True)
    assert y.shape == (8,100) and y.dtype == torch.float32 and y.isfinite().all()
    torch.testing.assert_close(ref,y,atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(single,y[:1],atol=2e-4,rtol=2e-4)
    models = [torch.jit.load('runs/r5/model.ts', map_location='cpu').eval(), fast]
    for m in models: m(x[:64])
    times = [[],[]]
    for j in range(4):
        for i in ([0,1] if j%2==0 else [1,0]):
            t = time.perf_counter()
            models[i](x[64*(j%2):64*(j%2+1)])
            times[i].append(time.perf_counter()-t)
    ratio = np.median(times[1])/np.median(times[0])
    print('64 samples r5 / fast',np.round(times,3).tolist(),'ratio',round(ratio,3),'10k seconds relative to r5/r6',np.round(np.array([92.218,156.323])*2*ratio,1).tolist(), 'absolute',round(np.median(times[1])*10000/64,1))

if __name__ == '__main__': main()
