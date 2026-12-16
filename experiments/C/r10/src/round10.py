"""Fixed R7 gate plus R9 on the hard branch. No fitting or checkpoint search."""
import argparse
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from gate10 import build, compile_gate
from se20 import MEAN


def diagnostic_data(preview):
    rng = np.random.default_rng(0)
    path = '/data/preview.npz' if preview else '/data/train.npz'
    with np.load(path, allow_pickle=False) as data:
        labels = data['labels']
        idx = np.concatenate([rng.choice(np.flatnonzero(labels == k), 5, replace=False) for k in range(100)])
        rng.shuffle(idx)
        x = torch.from_numpy(data['images'][idx]).permute(0,3,1,2).float().div_(255)
        y = torch.from_numpy(labels[idx]).long()
    # Half clean and half stressed to exercise the different exit paths.
    z = F.pad(x[::2], (4,4,4,4), mode='reflect')[:,:,1:33,6:38].clone()
    z[:,:,6:26,6:26] = torch.tensor(MEAN).reshape(1,3,1,1)
    x[::2] = z
    return x.contiguous(), y


def timed(model, x):
    model(x[:32])
    model(x[:32])
    start = time.perf_counter()
    pred = torch.cat([model(b) for b in x.split(128)])
    return pred, time.perf_counter() - start


@torch.no_grad()
def run(out, preview):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    x, y = diagnostic_data(preview)
    gate = build()
    assert all(not m.training for m in gate.modules())
    assert all(not p.requires_grad for p in gate.parameters())
    state = {k:v.clone() for k,v in gate.named_buffers()}
    eager, second, hard = gate.route(x)
    assert all(torch.equal(state[k],v) for k,v in gate.named_buffers())
    exits = torch.zeros(len(x),dtype=torch.long)
    exits[second] = 1
    exits[hard] = 2
    counts = torch.bincount(exits,minlength=3).tolist()
    path = out / 'model.ts'
    torch.jit.save(compile_gate(gate),str(path))
    size = path.stat().st_size
    assert size <= 300*1024**2
    del gate
    model = torch.jit.load(str(path),map_location='cpu').eval()
    pred, secs = timed(model,x)
    assert pred.dtype == torch.float32 and pred.shape == (len(x),100) and torch.isfinite(pred).all()
    torch.testing.assert_close(pred,eager,atol=5e-5,rtol=1e-5)
    examples = [int(torch.nonzero(exits==k)[0,0]) for k in range(3) if counts[k]]
    single = torch.cat([model(x[i:i+1]) for i in examples])
    torch.testing.assert_close(single,pred[examples],atol=5e-5,rtol=1e-5)
    perm = torch.randperm(len(x))[:64]
    shuffled = model(x[perm])
    torch.testing.assert_close(shuffled,pred[perm],atol=5e-5,rtol=1e-5)
    del model
    r7 = torch.jit.load('runs/r7/model.ts',map_location='cpu').eval()
    base, t7 = timed(r7,x)
    del r7
    r9 = torch.jit.load('runs/r9/model.ts',map_location='cpu').eval()
    extra, t9 = timed(r9,x)
    del r9
    reference = base.clone()
    reference[hard] = (2*base[hard] + extra[hard])/3
    torch.testing.assert_close(pred,reference,atol=5e-5,rtol=1e-5)
    good, old = pred.argmax(1).eq(y),base.argmax(1).eq(y)
    stats = dict(epochs=0,internal_checks=0,selected_step=0,selected_epoch=0,
        seed=0,source_rounds=[5,6,9],source_epochs=[295,285,295],
        first_exit=0.8,pair_exit=0.55,selection='fixed hard-branch six-view mean',
        diagnostic_only='training preview' if preview else 'training pool subset, no independent validation',
        diagnostic_n=len(x),exit_counts=counts,mean_views=1+(len(second)+4*len(hard))/len(x),
        W=int((good & ~old).sum()),L=int((old & ~good).sum()),
        hard_correct_r7=int(old[hard].sum()),hard_correct_r10=int(good[hard].sum()),
        nll_r7=float(F.cross_entropy(base,y)),nll_r10=float(F.cross_entropy(pred,y)),
        model_bytes=size,export_max_diff=float((pred-eager).abs().max()),
        reference_max_diff=float((pred-reference).abs().max()),
        single_max_diff=float((single-pred[examples]).abs().max()),
        shuffled_max_diff=float((shuffled-pred[perm]).abs().max()),
        cpu_seconds_r7=t7,cpu_seconds_r9=t9,cpu_seconds_r10=secs,
        cpu_relative_r7=secs/t7,cpu_relative_r9=secs/t9,
        cpu_linear_10000=secs*10000/len(x))
    (out/'metrics.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--out-dir',default='/out')
    args = parser.parse_args()
    if args.preview:
        with tempfile.TemporaryDirectory(dir='runs') as tmp:
            run(Path(tmp),True)
    else:
        out = Path(args.out_dir)
        out.mkdir(parents=True,exist_ok=True)
        run(out,False)
