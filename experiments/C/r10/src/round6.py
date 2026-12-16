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


from round1 import normalize, predict
from validate6 import student_report, teacher_report
from pair6 import paired_targets, frozen_snapshot, check_frozen, TargetLog
from aug2 import strong_batch
from asam import ASAM


from round5 import load_teacher, distill_loss


@torch.no_grad()
def check_export(net, loaded, raw, flip):
    net.eval()
    loaded.eval()
    mean = raw.new_tensor(MEAN).view(1,3,1,1)
    std = raw.new_tensor(STD).view(1,3,1,1)
    x = (raw-mean)/std
    ref = net(x)
    if flip:
        ref = (ref+net(x.flip(3)))*0.5
    z = loaded(raw)
    assert z.shape == (len(raw),100) and z.dtype == torch.float32 and torch.isfinite(z).all()
    one = loaded(raw[:1])
    torch.testing.assert_close(z,ref,atol=5e-4,rtol=1e-4)
    torch.testing.assert_close(one,z[:1],atol=5e-4,rtol=1e-4)
    return dict(export_max_diff=(z-ref).abs().max().item(), single_max_diff=(one-z[:1]).abs().max().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/out')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--val-per-class', type=int, default=20)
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
    ap.add_argument('--teacher-b', default='runs/r5/ema.pt')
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
    x, y, v, vy = load_pool('/data', out, a.val_per_class, a.split_seed)
    assert len(v) > 0
    y, vy = y.cuda(), vy.cuda()
    x, v = normalize(x.cuda()), normalize(v.cuda())
    probe = torch.randperm(len(x), generator=torch.Generator().manual_seed(1234))[:len(v)].cuda()
    px, py = x[probe], y[probe]
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    padded = F.pad(x, (4, 4, 4, 4), mode='reflect')
    del x
    net = make_net().to(device='cuda', memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    teacher = load_teacher(a.teacher).to(device='cuda', memory_format=torch.channels_last)
    teacher_b = load_teacher(a.teacher_b).to(device='cuda', memory_format=torch.channels_last)
    teachers = (teacher, teacher_b)
    snapshots = [frozen_snapshot(m) for m in teachers]
    with torch.no_grad():
        z4 = (predict(teacher,v), predict(teacher,v.flip(3)))
        z5 = (predict(teacher_b,v), predict(teacher_b,v.flip(3)))
        parent_tta = (z5[0]+z5[1])*0.5
        teacher_stats = teacher_report(z4,z5,vy,a.temperature)
    print('Frozen teachers', a.teacher, a.teacher_b, json.dumps(teacher_stats))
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
    print('SE34', params, 'train', len(y), 'val', len(vy), 'steps', total, 'device', torch.cuda.get_device_name(0))
    best_key, best_state, checks, step = None, None, 0, 0
    target = 'tta' if a.flip else 'val'
    started = time.monotonic()
    with (out / 'train_log.csv').open('w', newline='') as log:
        writer = None
        for epoch in range(1, a.epochs + 1):
            target_log = TargetLog(y.device)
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
                    qs = paired_targets(teacher, teacher_b, xb, a.temperature)
                    targets = qs[2]
                    logits = net(xb)
                    loss, ce, kd = distill_loss(logits, soft, targets, a.temperature, a.alpha, a.smoothing)
                target_log.update(plain, soft, qs, logits, a.temperature)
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
            row.update(target_log.summary())
            row.update(label_ce=ce_sum / len(y), kd_loss=kd_sum / len(y), teacher_agree=agree_sum / len(y))
            if epoch == 1 or epoch % 5 == 0 or epoch == a.epochs:
                checks += 1
                with torch.no_grad():
                    row.update(student_report(predict(ema,px),predict(ema,v),predict(ema,v.flip(3)),py,vy,parent_tta))
                key = (row[target + '_acc'], -row[target + '_nll'])
                if epoch >= 0.50 * a.epochs and (best_key is None or key > best_key):
                    best_key, best_epoch, best_step = key, epoch, step
                    best_state = {k: t.cpu() for k, t in ema.state_dict().items()}
                if epoch == 1 or epoch % 20 == 0 or epoch == a.epochs:
                    print('ep', epoch, ' '.join(f'{k}={row[k]:.4f}' for k in ('train_loss', 'label_ce', 'kd_loss', 'teacher_agree', 'aug_acc', 'clean_acc', 'val_acc', 'tta_acc', 'tta_nll', 'flip_disagree')))
            row['seconds'] = time.monotonic() - start
            if writer is None:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.flush()
    for frozen, snapshot in zip(teachers, snapshots):
        check_frozen(frozen, snapshot)
    seconds = time.monotonic() - started
    torch.save({'state_dict': best_state, 'epoch': best_epoch, 'config': vars(a)}, out / 'ema.pt')
    net.cpu().eval().load_state_dict(best_state)
    scripted = compile_net(net, a.flip)
    scripted.save(str(out / 'model.ts'))
    loaded = torch.jit.load(str(out / 'model.ts'), map_location='cpu').eval()
    raw = (v[:11]*std+mean).clamp(0,1).cpu().contiguous()
    export_report = check_export(net,loaded,raw,a.flip)
    metrics = dict(epochs=a.epochs, internal_checks=checks, selected_step=best_step, selected_epoch=best_epoch,
                   internal_acc=best_key[0], internal_nll=-best_key[1], train_seconds=round(seconds, 2),
                   params=params, seed=a.seed, config=vars(a), model_bytes=(out / 'model.ts').stat().st_size)
    metrics.update(export_report)
    metrics['teacher_diagnostics'] = teacher_stats
    metrics['frozen_verified'] = True
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
