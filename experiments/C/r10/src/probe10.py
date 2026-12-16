import time
import numpy as np
import torch
import torch.nn.functional as F
import pool, se20
from se34 import make_net
from gate7 import load_ema, reference
from se20 import compile_net


def load_student(r):
    if r in (5,6):
        student = load_ema(r)
    else:
        checkpoint = torch.load('runs/r9/ema.pt',map_location='cpu',weights_only=False)
        assert checkpoint['epoch'] == 295
        student = make_net()
        student.load_state_dict(checkpoint['state_dict'],strict=True)
    return compile_net(student.cpu().eval().requires_grad_(False),False)


def predict(net,x):
    return torch.cat([net(u) for u in x.split(64)])


def report(name,z,base,y,masks):
    ok = z.argmax(1).eq(y)
    prev = base.argmax(1).eq(y)
    wins,losses = ok & ~prev,prev & ~ok
    stats = [(int((wins&m).sum()),int((losses&m).sum())) for m in masks]
    print(name,'correct',int(ok.sum()),'W/L',int(wins.sum()),int(losses.sum()),'NLL',round(float(F.cross_entropy(z,y)),5),'by_exit',stats,flush=True)


@torch.no_grad()
def main():
    print('torch',torch.__version__,'threads',torch.get_num_threads(),'CPU',torch.backends.cpu.get_cpu_capability(),flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    with np.load('/data/preview.npz',allow_pickle=False) as d:
        raw = torch.from_numpy(d['images']).permute(0,3,1,2).float()/255
        y = torch.from_numpy(d['labels']).long()
    mean = getattr(pool,'MEAN',getattr(se20,'MEAN',(0.5071,0.4867,0.4408)))
    x = F.pad(raw,(4,4,4,4),mode='reflect')[:,:,1:33,6:38].clone()
    x[:,:,6:26,6:26] = torch.as_tensor(mean).reshape(1,3,1,1)
    views = []
    for r in (5,6,9):
        net = load_student(r)
        net(x[:8])
        start = time.perf_counter()
        z,zf = predict(net,x),predict(net,x.flip(3))
        assert z.shape == zf.shape == (len(y),100) and torch.isfinite(z+zf).all()
        print('R',r,'ms/view',round((time.perf_counter()-start)*500/len(y),3),'flip disagreement',int((z.argmax(1)!=zf.argmax(1)).sum()),flush=True)
        views.extend([z,zf])
        del net
    a,af,b,bf,c,cf = views
    for orientation,(u,uf,v,vf,w,wf) in enumerate([(a,af,b,bf,c,cf),(af,a,bf,b,cf,c)]):
        g,second,fourth = reference(u,uf,v,vf)
        masks = [~second,second&~fourth,fourth]
        print('orientation',orientation,'exit sizes',[int(m.sum()) for m in masks],flush=True)
        for name,z in [('R7',g),('R5tta',(u+uf)/2),('R9tta',(w+wf)/2),('R5+R6',(u+vf)/2),('R5+R9',(u+wf)/2),('three_views',(u+vf+w)/3),('six_views',(u+uf+v+vf+w+wf)/6)]:
            report(name,z,g,y,masks)
        r9 = (w+wf)/2
        err = g.argmax(1).ne(y)
        print('R7 errors',int(err.sum()),'R9 correct on errors',int((err&r9.argmax(1).eq(y)).sum()),'R7 top2 contains truth on errors',int((err&g.topk(2,1).indices.eq(y[:,None]).any(1)).sum()),flush=True)
    print('Stressed training-preview diagnostics only. Both orientations reuse the same images.',flush=True)

if __name__ == '__main__':
    main()
