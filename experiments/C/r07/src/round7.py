import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gate7 import compile_pair, load_ema, reference, FIRST_EXIT, PAIR_EXIT
from se20 import compile_net


def predict(model, x, batch=128):
    return torch.cat([model(v) for v in x.split(batch)])


def paired(z, base, y):
    correct = z.argmax(1).eq(y)
    before = base.argmax(1).eq(y)
    w = int((correct & ~before).sum())
    l = int((~correct & before).sum())
    return dict(n=len(y), correct=int(correct.sum()), acc=float(correct.double().mean()), nll=float(F.cross_entropy(z,y)), W=w, L=l, net_pp=100*(w-l)/len(y))


def bootstrap(z, base, y):
    delta = z.argmax(1).eq(y).int() - base.argmax(1).eq(y).int()
    by_class = delta[y.argsort()].numpy().reshape(100,20)
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(20):
        pick = rng.integers(0,20,size=(250,100,20))
        samples.extend(by_class[np.arange(100)[None,:,None],pick].mean(axis=(1,2))*100)
    return np.quantile(samples,[.025,.5,.975]).tolist()


@torch.no_grad()
def main():
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(0)
    out = Path('/out')
    out.mkdir(exist_ok=True)
    ids = json.loads(Path('runs/r5/val_ids.json').read_text())
    assert ids == json.loads(Path('runs/r6/val_ids.json').read_text())
    ids = np.asarray(ids,dtype=np.int64)
    assert ids.shape == (2000,) and len(np.unique(ids)) == 2000
    assert ids.min() >= 0 and ids.max() < 45000
    with np.load('/data/train.npz',allow_pickle=False) as data:
        x = torch.from_numpy(data['images'][ids]).permute(0,3,1,2).float()/255
        y = torch.from_numpy(data['labels'][ids]).long()
    assert torch.bincount(y,minlength=100).eq(20).all()
    path = out/'model.ts'
    # Serialize in memory so filesystem write failures surface as Python errors.
    import os
    print('Compiling frozen pair',flush=True)
    compiled = compile_pair()
    payload = compiled.save_to_buffer()
    del compiled
    assert 0 < len(payload) <= 300*2**20
    print('Serialized bytes',len(payload),'free bytes',os.statvfs(out).f_bavail*os.statvfs(out).f_frsize,flush=True)
    with path.open('wb') as f:
        buf = memoryview(payload)
        for start in range(0,len(buf),4*2**20):
            part = buf[start:start+4*2**20]
            if f.write(part) != len(part):
                raise OSError('Short write while saving model.ts')
        f.flush()
        os.fsync(f.fileno())
    assert path.stat().st_size == len(payload)
    del part, buf, payload
    assert path.stat().st_size <= 300*2**20
    model = torch.jit.load(str(path),map_location='cpu').eval()
    print('Export MiB',round(path.stat().st_size/2**20,3),'threads',torch.get_num_threads(),flush=True)
    views = []
    for r in (5,6):
        net = compile_net(load_ema(r),False)
        views.extend([predict(net,x),predict(net,x.flip(3))])
        del net
        print('Reference views ready',r,flush=True)
    a,af,b,bf = views
    parent = (a+af)*0.5
    sibling = (b+bf)*0.5
    full = (parent+sibling)*0.5
    ref,second,fourth = reference(*views)
    model(x[:32])
    t0 = time.perf_counter()
    actual = predict(model,x)
    elapsed = time.perf_counter()-t0
    assert actual.shape == (2000,100) and actual.dtype == torch.float32 and torch.isfinite(actual).all()
    maxdiff = float((actual-ref).abs().max())
    torch.testing.assert_close(actual,ref,atol=2e-4,rtol=2e-4)
    masks = (~second,second & ~fourth,fourth)
    idx = torch.cat([torch.nonzero(m).flatten()[:3] for m in masks])
    single = predict(model,x[idx],1)
    reordered = model(x[idx.flip(0)]).flip(0)
    torch.testing.assert_close(single,reordered,atol=2e-4,rtol=2e-4)
    single_diff = float((single-reordered).abs().max())
    reports = {name:paired(z,parent,y) for name,z in [('r5_original',a),('r5_tta',parent),('r6_tta',sibling),('two_views',(a+bf)*.5),('four_views',full),('gated',actual)]}
    reports['r5_tta_vs_original'] = paired(parent,a,y)
    reports['gated_vs_four'] = paired(actual,full,y)
    exits = [int(m.sum()) for m in masks]
    branches = {str(n):paired(actual[m],parent[m],y[m]) for n,m in zip((1,2,4),masks) if m.any()}
    avg_views = (exits[0]+2*exits[1]+4*exits[2])/len(y)
    baseline = torch.jit.load('runs/r5/model.ts',map_location='cpu').eval()
    baseline(x[:32])
    t0 = time.perf_counter()
    old = predict(baseline,x[:512])
    base_elapsed = time.perf_counter()-t0
    torch.testing.assert_close(old,parent[:512],atol=2e-4,rtol=2e-4)
    metrics = dict(epochs=0,internal_checks=1,selected_step=0,selected_epoch=0,seed=0,source_rounds=[5,6],source_epochs=[295,285],first_exit=FIRST_EXIT,pair_exit=PAIR_EXIT,model_bytes=path.stat().st_size,export_max_diff=maxdiff,single_max_diff=single_diff,exit_counts=exits,mean_views=avg_views,cpu_seconds_2000=elapsed,r5_cpu_seconds_512=base_elapsed,cpu_relative=(elapsed/len(y))/(base_elapsed/512),paired=reports,by_exit=branches,bootstrap_net_pp=bootstrap(actual,parent,y))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2),flush=True)


if __name__ == '__main__':
    main()
