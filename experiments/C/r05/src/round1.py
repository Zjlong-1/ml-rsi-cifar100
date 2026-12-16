import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from pool import load_pool
from se20 import MEAN, STD, make_net, compile_net


def normalize(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return x.float().div_(255).sub_(mean).div_(std)


@torch.no_grad()
def augment(padded, ids, cutout=16):
    n, d = len(ids), padded.device
    row = torch.arange(32, device=d).view(1, 32, 1)
    col = row.transpose(1, 2)
    oy, ox = torch.randint(9, (2, n, 1, 1), device=d)
    flip = torch.rand((n, 1, 1), device=d) < 0.5
    loc = (row + oy) * 40 + ox + torch.where(flip, 31 - col, col)
    loc = loc.reshape(n, 1, 1024).expand(-1, 3, -1)
    x = padded.index_select(0, ids).reshape(n, 3, 1600).gather(2, loc).view(n, 3, 32, 32)
    if cutout:
        top, left = torch.randint(32, (2, n, 1, 1), device=d) - cutout // 2
        mask = (row >= top) & (row < top + cutout) & (col >= left) & (col < left + cutout)
        x.masked_fill_(mask[:, None], 0.0)
    return x.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(b.contiguous(memory_format=torch.channels_last)).float() for b in x.split(256)])


@torch.no_grad()
def diagnostics(model, tx, ty, vx, vy):
    tr = predict(model, tx)
    orig = predict(model, vx)
    mirror = predict(model, vx.flip(3))
    out = {}
    for name, z, y in [('clean', tr, ty), ('val', orig, vy), ('tta', (orig + mirror) * 0.5, vy)]:
        out[name + '_acc'] = (z.argmax(1) == y).float().mean().item()
        out[name + '_nll'] = F.cross_entropy(z, y).item()
    out['flip_disagree'] = (orig.argmax(1) != mirror.argmax(1)).float().mean().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/out')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--val-per-class', type=int, default=20)
    ap.add_argument('--lr', type=float, default=0.16)
    ap.add_argument('--wd', type=float, default=0.0005)
    ap.add_argument('--smoothing', type=float, default=0.1)
    ap.add_argument('--cutout', type=int, default=16)
    ap.add_argument('--ema', type=float, default=0.996)
    ap.add_argument('--flip', action='store_true')
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    x, y, v, vy = load_pool('/data', out, a.val_per_class, a.split_seed)
    assert len(v) > 0
    y, vy = y.cuda(), vy.cuda()
    x, v = normalize(x.cuda()), normalize(v.cuda())
    probe = torch.randperm(len(x), generator=torch.Generator().manual_seed(1234))[:len(v)].cuda()
    px, py = x[probe], y[probe]
    padded = F.pad(x, (4, 4, 4, 4), mode='reflect')
    del x
    net = make_net().to(device='cuda', memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    def floats(m):
        return [t for t in m.state_dict().values() if t.is_floating_point()]
    src, dst = floats(net), floats(ema)
    groups = [{'params': [p for p in net.parameters() if p.ndim > 1], 'weight_decay': a.wd},
              {'params': [p for p in net.parameters() if p.ndim <= 1], 'weight_decay': 0.0}]
    opt = torch.optim.SGD(groups, lr=a.lr, momentum=0.9, nesterov=True, fused=True)
    steps = math.ceil(len(y) / a.batch_size)
    total, warm = a.epochs * steps, 5 * steps
    params = sum(p.numel() for p in net.parameters())
    print('SE20', params, 'train', len(y), 'val', len(vy), 'steps', total, 'device', torch.cuda.get_device_name(0))
    best_key, best_state, checks, step = None, None, 0, 0
    target = 'tta' if a.flip else 'val'
    started = time.monotonic()
    with (out / 'train_log.csv').open('w', newline='') as log:
        writer = None
        for epoch in range(1, a.epochs + 1):
            start = time.monotonic()
            sums = torch.zeros(2, device='cuda')
            net.train()
            order = torch.randperm(len(y), device='cuda')
            for ids in order.split(a.batch_size):
                step += 1
                if step <= warm:
                    lr = a.lr * (0.1 + 0.9 * step / warm)
                else:
                    lr = a.lr * (0.001 + 0.999 * (1 + math.cos(math.pi * (step - warm) / (total - warm))) / 2)
                for group in opt.param_groups:
                    group['lr'] = lr
                xb, yb = augment(padded, ids, a.cutout), y[ids]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = net(xb)
                    loss = F.cross_entropy(logits, yb, label_smoothing=a.smoothing)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(dst, src, max(1 - a.ema, 10.0 / (step + 9)))
                    sums[0] += loss.detach() * len(ids)
                    sums[1] += (logits.argmax(1) == yb).sum()
            train_loss, train_acc = (sums / len(y)).tolist()
            if not math.isfinite(train_loss):
                raise RuntimeError('Non-finite training loss at epoch ' + str(epoch))
            row = dict(epoch=epoch, lr=lr, train_loss=train_loss, aug_acc=train_acc)
            if epoch == 1 or epoch % 5 == 0 or epoch == a.epochs:
                checks += 1
                row.update(diagnostics(ema, px, py, v, vy))
                key = (row[target + '_acc'], -row[target + '_nll'])
                if epoch >= 0.75 * a.epochs and (best_key is None or key > best_key):
                    best_key, best_epoch, best_step = key, epoch, step
                    best_state = {k: t.cpu() for k, t in ema.state_dict().items()}
                if epoch == 1 or epoch % 20 == 0 or epoch == a.epochs:
                    print('ep', epoch, ' '.join(f'{k}={row[k]:.4f}' for k in ('train_loss', 'aug_acc', 'clean_acc', 'val_acc', 'tta_acc', 'tta_nll', 'flip_disagree')))
            row['seconds'] = time.monotonic() - start
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
    seconds = time.monotonic() - started
    torch.save({'state_dict': best_state, 'epoch': best_epoch, 'config': vars(a)}, out / 'ema.pt')
    net.cpu().eval().load_state_dict(best_state)
    scripted = compile_net(net, a.flip)
    scripted.save(str(out / 'model.ts'))
    loaded = torch.jit.load(str(out / 'model.ts'), map_location='cpu').eval()
    with torch.no_grad():
        for n in (1, 7):
            z = loaded(torch.rand(n, 3, 32, 32))
            assert z.shape == (n, 100) and z.dtype == torch.float32 and torch.isfinite(z).all()
    metrics = dict(epochs=a.epochs, internal_checks=checks, selected_step=best_step, selected_epoch=best_epoch,
                   internal_acc=best_key[0], internal_nll=-best_key[1], train_seconds=round(seconds, 2),
                   params=params, seed=a.seed, config=vars(a), model_bytes=(out / 'model.ts').stat().st_size)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
