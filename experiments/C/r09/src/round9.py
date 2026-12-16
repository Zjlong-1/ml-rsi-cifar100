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
from se20 import MEAN, STD, compile_net
from se34 import make_net, PathSampler


from round1 import normalize, diagnostics
from aug2 import strong_batch
from asam import ASAM


def load_teacher(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    teacher = make_net()
    teacher.load_state_dict(checkpoint['state_dict'], strict=True)
    teacher.eval().requires_grad_(False)
    return teacher


@torch.no_grad()
def teacher_targets(teacher, x, temperature):
    return F.softmax(teacher(x).float() / temperature, dim=1)


def distill_loss(logits, soft, targets, temperature, alpha, smoothing=0.0):
    ce = F.cross_entropy(logits.float(), soft, label_smoothing=smoothing)
    log_student = F.log_softmax(logits.float() / temperature, dim=1)
    kd = F.kl_div(log_student, targets, reduction='batchmean') * temperature ** 2
    return (1.0 - alpha) * ce + alpha * kd, ce, kd


from pool import indices
from round1 import predict
from se20 import Deploy


def probe_indices(labels, seed=0):
    original, added = indices(labels.cpu().numpy(), 20, seed)
    order = torch.randperm(len(original), generator=torch.Generator().manual_seed(1234))[:len(added)]
    old = torch.from_numpy(original)[order]
    new = torch.from_numpy(added)
    assert len(old) == len(new) == 2000
    assert len(torch.unique(torch.cat((old, new)))) == 4000
    return old, new


@torch.no_grad()
def train_probes(model, images, labels, teacher_pred=None):
    assert not model.training
    raw = predict(model, images).float()
    flip = predict(model, images.flip(3)).float()
    tta = (raw + flip) * 0.5
    assert torch.isfinite(tta).all()
    pred = tta.argmax(1)
    stats = {}
    for group, sl in [('old', slice(0, 2000)), ('added', slice(2000, 4000))]:
        y = labels[sl]
        correct = pred[sl].eq(y)
        plain = raw[sl].argmax(1).eq(y)
        stats[group + '_acc'] = plain.float().mean().item()
        stats[group + '_tta_acc'] = correct.float().mean().item()
        stats[group + '_tta_nll'] = F.cross_entropy(tta[sl], y).item()
        stats[group + '_flip_disagree'] = raw[sl].argmax(1).ne(flip[sl].argmax(1)).float().mean().item()
        stats[group + '_tta_w'] = int((correct & ~plain).sum())
        stats[group + '_tta_l'] = int((~correct & plain).sum())
        if teacher_pred is not None:
            tc = teacher_pred[sl].eq(y)
            stats[group + '_teacher_w'] = int((correct & ~tc).sum())
            stats[group + '_teacher_l'] = int((~correct & tc).sum())
            stats[group + '_teacher_agree'] = pred[sl].eq(teacher_pred[sl]).float().mean().item()
    return stats, pred


@torch.no_grad()
def verify_export(net, loaded, sample):
    eager = Deploy(net.cpu().eval(), True).eval()
    expected = eager(sample)
    batch = loaded(sample)
    single = torch.cat([loaded(sample[i:i+1]) for i in range(min(3, len(sample)))])
    assert batch.shape == (len(sample), 100) and batch.dtype == torch.float32
    assert torch.isfinite(batch).all() and torch.isfinite(single).all()
    torch.testing.assert_close(batch, expected, atol=1e-3, rtol=2e-4)
    torch.testing.assert_close(single, batch[:len(single)], atol=1e-3, rtol=2e-4)
    return dict(export_max_abs=(batch-expected).abs().max().item(), batch_max_abs=(single-batch[:len(single)]).abs().max().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/out')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--export-epoch', type=int, default=295)
    ap.add_argument('--lr', type=float, default=0.16)
    ap.add_argument('--wd', type=float, default=0.0005)
    ap.add_argument('--smoothing', type=float, default=0.0)
    ap.add_argument('--cutout', type=int, default=16)
    ap.add_argument('--ema', type=float, default=0.996)
    ap.add_argument('--flip', action='store_true')
    ap.add_argument('--cutmix', type=float, default=0.5)
    ap.add_argument('--rho', type=float, default=0.5)
    ap.add_argument('--eta', type=float, default=0.01)
    ap.add_argument('--drop-path', type=float, default=0.15)
    ap.add_argument('--teacher', default='runs/r4/ema.pt')
    ap.add_argument('--temperature', type=float, default=2.0)
    ap.add_argument('--alpha', type=float, default=0.5)
    a = ap.parse_args()
    if not (0 <= a.alpha <= 1 and math.isfinite(a.temperature) and a.temperature > 0):
        raise ValueError('Invalid distillation configuration')
    assert 0 <= a.cutmix <= 1 and 0 <= a.cutout <= 32
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    assert a.flip and 1 <= a.export_epoch <= a.epochs
    x, y, empty_x, empty_y = load_pool('/data', out, None, a.split_seed)
    assert len(x) == 45000 and len(empty_y) == 0
    old, added = probe_indices(y, a.split_seed)
    audit_input = x[added[:8]].float().div(255)
    probe = torch.cat((old, added)).cuda()
    y = y.cuda()
    x = normalize(x.cuda())
    px, py = x[probe], y[probe]
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    padded = F.pad(x, (4, 4, 4, 4), mode='reflect')
    del x
    net = make_net().to(device='cuda', memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    teacher = load_teacher(a.teacher).to(device='cuda', memory_format=torch.channels_last)
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    frozen = {k: t.detach().cpu().clone() for k, t in teacher.state_dict().items()}
    teacher_diag, teacher_pred = train_probes(teacher, px, py)
    (out / 'teacher_diagnostics.json').write_text(json.dumps(teacher_diag, indent=2))
    print('Teacher on training probes', teacher_diag)
    print('Frozen teacher', a.teacher, 'temperature', a.temperature, 'alpha', a.alpha)
    def floats(m):
        return [t for t in m.state_dict().values() if t.is_floating_point()]
    src, dst = floats(net), floats(ema)
    groups = [{'params': [p for p in net.parameters() if p.ndim > 1], 'weight_decay': a.wd},
              {'params': [p for p in net.parameters() if p.ndim <= 1], 'weight_decay': 0.0}]
    opt = torch.optim.SGD(groups, lr=a.lr, momentum=0.9, nesterov=True, fused=True)
    sam = ASAM(net, rho=a.rho, eta=a.eta)
    paths = PathSampler(net, a.drop_path)
    steps = math.ceil(len(y) / a.batch_size)
    total, warm = a.epochs * steps, 5 * steps
    params = sum(p.numel() for p in net.parameters())
    print('SE34', params, 'train', len(y), 'val', 0, 'steps', total, 'device', torch.cuda.get_device_name(0))
    best_state, best_step, checks, step = None, None, 0, 0
    started = time.monotonic()
    with (out / 'train_log.csv').open('w', newline='') as log:
        writer = None
        for epoch in range(1, a.epochs + 1):
            start = time.monotonic()
            sums = torch.zeros(7, device='cuda')
            p_mix = a.cutmix * min(1.0, (a.epochs - epoch) / max(1.0, 0.1 * a.epochs))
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
                yb = y[ids]
                xb, soft, plain = strong_batch(padded, ids, yb, mean, std, a.cutout, p_mix)
                paths.draw(len(ids))
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    targets = teacher_targets(teacher, xb, a.temperature)
                    logits = net(xb)
                    loss, ce, kd = distill_loss(logits, soft, targets, a.temperature, a.alpha, a.smoothing)
                loss.backward()
                sam.perturb()
                try:
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        perturbed_loss, _, _ = distill_loss(net(xb), soft, targets, a.temperature, a.alpha, a.smoothing)
                    perturbed_loss.backward()
                finally:
                    sam.restore()
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(dst, src, max(1 - a.ema, 10.0 / (step + 9)))
                    sums[0] += loss.detach() * len(ids)
                    sums[1] += ((logits.argmax(1) == yb) & plain).sum()
                    sums[2] += plain.sum()
                    sums[3] += perturbed_loss.detach() * len(ids)
                    sums[4] += ce.detach() * len(ids)
                    sums[5] += kd.detach() * len(ids)
                    sums[6] += (logits.argmax(1) == targets.argmax(1)).sum()
            loss_sum, correct_plain, count_plain, perturbed_sum, ce_sum, kd_sum, agree_sum = sums.tolist()
            train_loss = loss_sum / len(y)
            train_acc = correct_plain / max(1, count_plain)
            perturb_gap = perturbed_sum / len(y) - train_loss
            if not (math.isfinite(train_loss) and math.isfinite(perturb_gap)):
                raise RuntimeError('Non-finite training loss at epoch ' + str(epoch))
            row = dict(epoch=epoch, lr=lr, train_loss=train_loss, perturb_gap=perturb_gap, aug_acc=train_acc, cutmix_p=p_mix, unmixed_count=int(count_plain))
            row.update(label_ce=ce_sum / len(y), kd_loss=kd_sum / len(y), teacher_agree=agree_sum / len(y))
            if epoch == 1 or epoch % 5 == 0 or epoch == a.epochs:
                diag, _ = train_probes(ema, px, py, teacher_pred)
                row.update(diag)
                checks += 1
                print('Training probes', epoch, 'loss', round(train_loss, 5), 'old', round(diag['old_tta_acc'], 5), 'added', round(diag['added_tta_acc'], 5), 'added NLL', round(diag['added_tta_nll'], 5))
            if epoch == a.export_epoch:
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                best_step = step
            row['epoch_seconds'] = round(time.monotonic() - start, 3)
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
    seconds = time.monotonic() - started
    assert step == total and best_step == a.export_epoch * steps and best_state is not None
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    assert all(torch.equal(t.cpu(), frozen[k]) for k, t in teacher.state_dict().items())
    assert all(torch.isfinite(t).all() for t in best_state.values() if t.is_floating_point())
    assert all((t >= 0).all() for k, t in best_state.items() if k.endswith('running_var'))
    torch.save({'state_dict': best_state, 'epoch': a.export_epoch, 'config': vars(a)}, out / 'ema.pt')
    net.cpu().eval().load_state_dict(best_state)
    scripted = compile_net(net, True)
    scripted.save(str(out / 'model.ts'))
    loaded = torch.jit.load(str(out / 'model.ts'), map_location='cpu').eval()
    audit = verify_export(net, loaded, audit_input)
    model_bytes = (out / 'model.ts').stat().st_size
    assert model_bytes <= 300 * 1024**2
    metrics = dict(epochs=a.epochs, internal_checks=0, training_probe_checks=checks,
                   selected_step=best_step, selected_epoch=a.export_epoch, total_steps=step,
                   selection='fixed EMA epoch, no validation', train_size=len(y), val_size=0,
                   train_seconds=round(seconds, 2), params=params, seed=a.seed, config=vars(a),
                   model_bytes=model_bytes, teacher_frozen=True, **audit)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
