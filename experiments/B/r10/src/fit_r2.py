"""R2: SE residual CNN with SAM, EMA and horizontal flip averaging."""
import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from pool import load_pool
from aug import CifarAugment
from resnet import CifarResNet, export_model


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='/data')
    p.add_argument('--out-dir', default='/out')
    p.add_argument('--epochs', type=int, default=240)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--depths', type=int, nargs=4, default=(1,2,3,2))
    p.add_argument('--drop-path', type=float, default=0.10)
    p.add_argument('--lr', type=float, default=0.2)
    p.add_argument('--weight-decay', type=float, default=0.0005)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--smoothing', type=float, default=0.03)
    p.add_argument('--ema-decay', type=float, default=0.998)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--val-per-class', type=int, default=20)
    p.add_argument('--eval-period', type=int, default=5)
    p.add_argument('--select', choices=['loss','acc','last'], default='loss')
    return p.parse_args(argv)


class EMA:
    def __init__(self, net, decay):
        self.net = copy.deepcopy(net).eval().requires_grad_(False)
        self.decay = decay
        self.n = 0
        self.live, self.shadow = [], []
        src = net.state_dict()
        for k, v in self.net.state_dict().items():
            if v.is_floating_point():
                self.live.append(src[k])
                self.shadow.append(v)

    @torch.no_grad()
    def update(self, interval):
        self.n += 1
        d = min(self.decay ** interval, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(self.shadow, self.live, 1.0 - d)


def schedule(a, step, steps_per_epoch):
    total = a.epochs * steps_per_epoch
    warm = a.warmup * steps_per_epoch
    if step < warm:
        lr = a.lr * (0.1 + 0.9 * step / max(1, warm))
    else:
        q = (step - warm) / max(1, total - warm - 1)
        lr = a.lr * (0.005 + 0.995 * 0.5 * (1 + math.cos(math.pi * q)))
    progress = step / max(1, total - 1)
    strength = min(1., 0.25 + 5. * (1. - progress))
    return lr, strength


def stats(x):
    std, mean = torch.std_mean(x.float().div_(255), dim=(0,2,3), correction=0)
    return mean, std.clamp_min(1e-6)


def normalized(x, mean, std):
    z = x.float().div_(255)
    z = (z - mean.view(1,3,1,1)) / std.view(1,3,1,1)
    return z.contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def evaluate(net, x, y, bs=256):
    net.eval()
    total = torch.zeros(2, device=x.device)
    for i in range(0, len(y), bs):
        target = y[i:i+bs]
        logits = net(x[i:i+bs]).float()
        total[0] += F.cross_entropy(logits, target, reduction='sum')
        total[1] += (logits.argmax(1) == target).sum()
    loss, acc = (total / len(y)).tolist()
    if not math.isfinite(loss):
        raise RuntimeError('Non-finite validation loss')
    return loss, acc


def setup_optimizer(net, a):
    groups = [dict(params=[p for p in net.parameters() if p.ndim >= 2], weight_decay=a.weight_decay),
              dict(params=[p for p in net.parameters() if p.ndim < 2], weight_decay=0.)]
    return torch.optim.SGD(groups, lr=a.lr, momentum=0.9, nesterov=True, fused=True)


def main(network_cls=CifarResNet, augment_cls=CifarAugment, augmentation_description=None):
    a = options()
    assert 0 <= a.warmup < a.epochs and a.eval_period > 0
    assert a.val_per_class > 0 or a.select == 'last'
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True, parents=True)
    tr, ty, va, vy = load_pool(a.data_dir, out, a.val_per_class or None, a.split_seed)
    probe = tr[:12].float().div_(255)
    tr, ty, va, vy = (v.to(device) for v in (tr,ty,va,vy))
    mean, std = stats(tr)
    aug = augment_cls(tr, ty, mean, std, seed=a.seed)
    if len(vy):
        va = normalized(va, mean, std)
    diagnostic_ids = torch.randperm(len(ty), generator=torch.Generator().manual_seed(178))[:2000].to(device)
    diagnostic_x = normalized(tr[diagnostic_ids], mean, std)
    diagnostic_y = ty[diagnostic_ids]
    assert min(a.depths) > 0 and 0 <= a.drop_path < 1
    architecture = dict(widths=(64,128,256,512), depths=tuple(a.depths), drop_path=a.drop_path, se=True)
    net = network_cls(**architecture).to(device=device, memory_format=torch.channels_last)
    ema = EMA(net, a.ema_decay)
    opt = setup_optimizer(net, a)
    from sam_r2 import SAMStep, FlipAverage
    sam = SAMStep(net, rho=0.10)
    val_net = FlipAverage(ema.net).eval()
    n = len(ty)
    iters = math.ceil(n / a.batch_size)
    config = dict(args=vars(a), architecture=architecture, model_class=network_cls.__name__, mean=mean.tolist(), std=std.tolist(),
                  parameters=sum(p.numel() for p in net.parameters()), train_size=n, val_size=len(vy),
                  tta='horizontal flip logit average', optimizer='SAM rho=0.10 + Nesterov SGD momentum 0.9, no decay on 1D parameters',
                  schedule='linear warmup then cosine to 0.005 of peak',
                  augmentation='CutMix p=0.5 or cutout 16, strength 1 until 85% then linear to 0.25',
                  ema_interval=4, precision='bfloat16 autocast')
    if augmentation_description is not None:
        config['augmentation'] = augmentation_description
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    print('training', n, 'validation', len(vy), 'parameters', config['parameters'], 'steps/epoch', iters)
    best_key, best_state, best_info = None, None, None
    checks = step = since_ema = 0
    start = time.perf_counter()
    with (out / 'train_log.csv').open('w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['epoch','step','lr','strength','aug_loss','soft_acc','clean_train_loss','clean_train_acc','val_loss','val_acc','seconds'])
        for epoch in range(1, a.epochs + 1):
            tic = time.perf_counter()
            net.train()
            order = torch.randperm(n, device=device)
            totals = torch.zeros(2, device=device)
            for idx in order.split(a.batch_size):
                lr, strength = schedule(a, step, iters)
                for group in opt.param_groups:
                    group['lr'] = lr
                x, target = aug(idx, strength=strength, cutmix=0.5, cutout=16)
                logits, loss = sam(x, target, opt, a.smoothing)
                step += 1
                since_ema += 1
                if since_ema == 4 or step == epoch * iters:
                    ema.update(since_ema)
                    since_ema = 0
                with torch.no_grad():
                    totals[0] += loss.detach() * len(idx)
                    totals[1] += target.gather(1, logits.argmax(1, keepdim=True)).sum()
            train_loss, soft_acc = (totals / n).tolist()
            if not math.isfinite(train_loss):
                raise RuntimeError(f'Non-finite training loss at epoch {epoch}')
            cl = ca = vl = acc = None
            if epoch == 1 or epoch % a.eval_period == 0 or epoch == a.epochs:
                cl, ca = evaluate(ema.net, diagnostic_x, diagnostic_y)
                if len(vy):
                    vl, acc = evaluate(val_net, va, vy)
                    checks += 1
                if a.select == 'last':
                    key = (-epoch,)
                elif a.select == 'loss':
                    key = (vl, -acc)
                else:
                    key = (-acc, vl)
                if best_key is None or key < best_key:
                    best_key = key
                    best_info = dict(selected_epoch=epoch, selected_step=step,
                                     selected_val_loss=vl, selected_val_acc=acc,
                                     selected_clean_train_acc=ca)
                    best_state = {k: v.detach().cpu() for k,v in ema.net.state_dict().items()}
                if epoch == 1 or epoch % 20 == 0 or epoch == a.epochs:
                    print(f'ep={epoch} lr={lr:.5f} aug_loss={train_loss:.4f} clean={ca:.4f} val_loss={vl} val_acc={acc} best_ep={best_info["selected_epoch"]}', flush=True)
            elapsed = time.perf_counter() - tic
            log.writerow([epoch,step,lr,strength,train_loss,soft_acc,cl,ca,vl,acc,round(elapsed,3)])
            f.flush()
    assert best_state is not None
    saved = network_cls(**architecture).eval()
    saved.load_state_dict(best_state)
    mean, std = mean.cpu(), std.cpu()
    torch.save(dict(model=best_state, mean=mean, std=std, architecture=architecture, model_class=network_cls.__name__,
                    selection=best_info), out / 'ema.pt')
    with torch.inference_mode():
        predictor = FlipAverage(saved).eval()
        ref = predictor((probe - mean.view(1,3,1,1)) / std.view(1,3,1,1))
        ts = export_model(predictor, mean, std)
        ts.save(str(out / 'model.ts'))
        reloaded = torch.jit.load(str(out / 'model.ts'), map_location='cpu').eval()
        logits = reloaded(probe)
        assert logits.shape == (len(probe),100) and logits.dtype == torch.float32
        assert torch.isfinite(logits).all() and (out / 'model.ts').stat().st_size <= 300 * 2**20
        export_error = (ref - logits).abs().max().item()
        independent_error = (reloaded(probe[:1]) - logits[:1]).abs().max().item()
    metrics = dict(epochs=a.epochs, steps=step, internal_checks=checks,
                   seconds=round(time.perf_counter()-start,2), parameters=config['parameters'],
                   export_max_error=export_error, single_image_max_error=independent_error, **best_info)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
