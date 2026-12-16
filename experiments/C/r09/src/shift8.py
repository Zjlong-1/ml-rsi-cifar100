"""第8轮诊断。仅检查已冻结的第7轮模型，不更新参数。"""
import time
import numpy as np
import torch
import torch.nn.functional as F

@torch.inference_mode()
def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print('cpu',torch.backends.cpu.get_cpu_capability(),'threads',torch.get_num_threads(),'quant',torch.backends.quantized.supported_engines)
    p=np.load('/data/preview.npz')
    ids=np.concatenate([np.flatnonzero(p['labels']==c)[:2] for c in range(100)])
    x=torch.from_numpy(p['images'][ids]).permute(0,3,1,2).float()/255
    y=torch.from_numpy(p['labels'][ids]).long()
    net=torch.jit.load('runs/r7/model.ts',map_location='cpu').eval()
    def predict(a):
        return torch.cat([net(b.contiguous()) for b in a.split(64)])
    def report(name,z,ref):
        a,b=z.argmax(1),ref.argmax(1)
        ca,cb=a.eq(y),b.eq(y)
        ranks=(z>z.gather(1,y[:,None])).sum(1)+1
        print(name,'n',len(y),'correct',int(ca.sum()),'rank2-5',int(((ranks>=2)&(ranks<=5)).sum()),'nll',round(F.cross_entropy(z,y).item(),5),'changed',int((a!=b).sum()),'W',int((ca&~cb).sum()),'L',int((~ca&cb).sum()),'mean_conf',round(z.softmax(1).amax(1).mean().item(),4),flush=True)
    t=time.perf_counter()
    for mask in (False,True):
        v=x.clone()
        if mask:
            v[:,:,10:22,10:22]=torch.tensor([0.5071,0.4867,0.4408])[None,:,None,None]
        name='occluded' if mask else 'clean'
        ref=predict(v)
        report(name,ref,ref)
        pad=F.pad(v,(2,2,2,2),mode='reflect')
        for shift in (1,2):
            z=predict(pad[:,:,2:34,2-shift:34-shift])
            report(name+'_right'+str(shift),z,ref)
        report(name+'_flip',predict(v.flip(3)),ref)
    print('elapsed',round(time.perf_counter()-t,2))
if __name__=='__main__':main()
