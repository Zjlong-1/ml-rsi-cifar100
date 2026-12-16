import io, time
import numpy as np
import torch
from round9 import probe_indices, load_teacher, verify_export, compile_net, teacher_targets, distill_loss
from round1 import normalize

torch.set_num_threads(4)
torch.manual_seed(0)
y=torch.arange(100).repeat_interleave(450)
old,added=probe_indices(y)
assert torch.equal(torch.bincount(y[added]),torch.full((100,),20))
assert len(torch.unique(torch.cat((old,added))))==4000
print('probe split OK; steps per epoch', (len(y)+255)//256, 'export step',295*((len(y)+255)//256))
z=np.load('/data/preview.npz')
x=torch.from_numpy(z['images'][:128]).permute(0,3,1,2).float()/255
labels=torch.from_numpy(z['labels'][:128]).long()
teacher=load_teacher('runs/r4/ema.pt')
frozen={k:v.clone() for k,v in teacher.state_dict().items()}
with torch.no_grad():
    targets=teacher_targets(teacher,normalize(torch.from_numpy(z["images"][:8]).permute(0,3,1,2)),2.0)
    torch.testing.assert_close(targets.sum(1),torch.ones(8))
    assert all(torch.equal(t,frozen[k]) for k,t in teacher.state_dict().items())
    logits=torch.randn(8,100)
    soft=torch.nn.functional.one_hot(labels[:8],100).float()
    loss,ce,kd=distill_loss(logits,soft,targets,2.,.5)
    assert torch.isfinite(loss) and torch.allclose(loss,(ce+kd)/2)
    print('teacher frozen, targets and loss OK')
del teacher,frozen
net=load_teacher('runs/r5/ema.pt')
script=compile_net(net,True)
buf=script.save_to_buffer()
loaded=torch.jit.load(io.BytesIO(buf),map_location='cpu').eval()
print('MiB',len(buf)/1024**2,'audit',verify_export(net,loaded,x[:8]))
with torch.inference_mode():
    loaded(x[:32])
    start=time.perf_counter()
    result=loaded(x)
    elapsed=time.perf_counter()-start
    assert torch.isfinite(result).all() and result.shape==(len(x),100)
    print('preview CPU seconds',round(elapsed,3),'linear 10k estimate',round(elapsed*10000/len(x),2))
