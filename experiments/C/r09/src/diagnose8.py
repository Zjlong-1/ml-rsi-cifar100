"""Paired holdout diagnostics for the prespecified round 8 student."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from se20 import MEAN, STD


def verify_teacher(teacher, path):
    assert not any(m.training for m in teacher.modules())
    assert not any(p.requires_grad or p.grad is not None for p in teacher.parameters())
    saved = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
    current = teacher.state_dict()
    assert current.keys() == saved.keys()
    for k, t in current.items():
        assert torch.equal(t.detach().cpu(), saved[k]), 'Frozen teacher changed: ' + k


def paired(z, ref, y):
    good = z.argmax(1).eq(y)
    old = ref.argmax(1).eq(y)
    w = int((good & ~old).sum())
    l = int((old & ~good).sum())
    result = dict(W=w, L=l, net_pp=100*(w-l)/len(y), both_wrong=int((~good & ~old).sum()),
                  disagree=int(z.argmax(1).ne(ref.argmax(1)).sum()))
    if len(y) == 2000 and torch.all(torch.bincount(y, minlength=100) == 20):
        delta = (good.int()-old.int())[y.argsort()].reshape(100,20).numpy()
        rng = np.random.default_rng(8417)
        draws = []
        for _ in range(20):
            idx = rng.integers(0,20,size=(100,100,20))
            draws.extend(delta[np.arange(100)[None,:,None],idx].mean(axis=(1,2))*100)
        result['stratified_bootstrap95_pp'] = np.percentile(draws,[2.5,97.5]).tolist()
    return result


def summary(z, y):
    assert z.shape == (len(y),100) and z.dtype == torch.float32 and torch.isfinite(z).all()
    return dict(top1=float(z.argmax(1).eq(y).double().mean()), nll=float(F.cross_entropy(z,y)))


@torch.no_grad()
def predict(model, x, batch=128):
    model(x[:min(len(x),batch)])
    start = time.perf_counter()
    logits = torch.cat([model(b) for b in x.split(batch)])
    return logits, time.perf_counter()-start


@torch.no_grad()
def audit(net, deployed, v, vy, flip=True):
    assert not any(m.training for m in net.modules())
    for k, t in net.state_dict().items():
        if t.is_floating_point():
            assert torch.isfinite(t).all(), k
        if k.endswith('running_var'):
            assert (t >= 0).all(), k
    v = v.detach().cpu().float().contiguous()
    y = vy.detach().cpu().long()
    mean = torch.tensor(MEAN).view(1,3,1,1)
    std = torch.tensor(STD).view(1,3,1,1)
    raw = ((v*std+mean)*255).round().clamp(0,255)/255
    normalized = (raw-mean)/std
    assert (normalized-v).abs().max() < 1e-4, 'Check holdout normalization'
    z, elapsed = predict(deployed,raw)
    orig = torch.cat([net(b) for b in normalized.split(128)])
    n = min(16,len(y))
    eager = orig[:n]
    if flip:
        eager = (eager + net(normalized[:n].flip(3)))*0.5
    single = torch.cat([deployed(raw[i:i+1]) for i in range(min(5,n))])
    export_delta = float((eager-z[:n]).abs().max())
    batch_delta = float((single-z[:len(single)]).abs().max())
    assert export_delta < 0.002 and batch_delta < 0.002, (export_delta,batch_delta)
    result = dict(n=len(y), student=summary(z,y), single_view=summary(orig,y),
                  tta_vs_single=paired(z,orig,y), cpu_seconds=elapsed,
                  cpu_threads=torch.get_num_threads(), export_delta=export_delta,
                  batch_delta=batch_delta, estimated_10k_seconds=elapsed*10000/len(y))
    for r in (5,7):
        ref = torch.jit.load(f'runs/r{r}/model.ts',map_location='cpu').eval()
        old, seconds = predict(ref,raw)
        result[f'r{r}'] = dict(**summary(old,y), cpu_seconds=seconds,
                               speed_ratio=elapsed/seconds, student_vs_reference=paired(z,old,y))
        del ref, old
    return result


if __name__ == '__main__':
    import io
    from round8 import make_student, load_teacher, compile_net
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(0)
    with np.load('/data/preview.npz',allow_pickle=False) as data:
        raw = torch.from_numpy(data['images'][:16]).permute(0,3,1,2).float()/255
        y = torch.from_numpy(data['labels'][:16]).long()
    v = (raw-torch.tensor(MEAN).view(1,3,1,1))/torch.tensor(STD).view(1,3,1,1)
    teacher = load_teacher('runs/r4/ema.pt')
    with torch.no_grad():
        teacher(v[:2])
    verify_teacher(teacher,'runs/r4/ema.pt')
    del teacher
    net = make_student().eval()
    buf = io.BytesIO()
    torch.jit.save(compile_net(net,True),buf)
    print('student MiB',round(buf.tell()/2**20,3))
    buf.seek(0)
    deployed = torch.jit.load(buf,map_location='cpu').eval()
    print('preview only, untrained student',json.dumps(audit(net,deployed,v,y)))
    labels = torch.arange(100).repeat_interleave(20)
    ref = F.one_hot(labels,100).float()
    test = ref.clone()
    test[:10] = test[:10].roll(1,1)
    ref[10:25] = ref[10:25].roll(1,1)
    p = paired(test,ref,labels)
    assert p['W']==15 and p['L']==10 and p['net_pp']==0.25
    print('synthetic paired check',p)
