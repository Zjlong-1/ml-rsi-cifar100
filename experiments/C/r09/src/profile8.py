import collections,time,torch,numpy as np

torch.set_num_threads(4)
@torch.inference_mode()
def profile():
    x=torch.from_numpy(np.load('/data/preview.npz')['images'][:64]).permute(0,3,1,2).float()/255
    for r in (5,7):
        net=torch.jit.load(f'runs/r{r}/model.ts',map_location='cpu').eval()
        nodes=list(net.inlined_graph.nodes())
        ops=collections.Counter(n.kind() for n in nodes)
        print('round',r,'ops',[(k,v) for k,v in ops.items() if any(s in k for s in ('conv','batch_norm','contiguous','permute','flip','cat'))])
        for n in nodes:
            if n.kind()=='prim::Constant':
                v=n.output().toIValue()
                if isinstance(v,torch.Tensor) and v.ndim==4 and v.shape[-1]==3:
                    print('conv weight',tuple(v.shape),v.stride());break
        ref=None
        for fmt in (torch.contiguous_format,torch.channels_last):
            z=x.contiguous(memory_format=fmt)
            y=net(z)
            if ref is None:ref=y.clone()
            times=[]
            for i in range(3):
                t=time.perf_counter();y=net(z);times.append(time.perf_counter()-t)
            print(str(fmt),'64 images seconds',np.round(times,3),'max_delta',float((ref-y).abs().max()),'top1_diff',int((ref.argmax(1)!=y.argmax(1)).sum()))
if __name__=='__main__':profile()
