"""Baseline training script for CIFAR-100 (train on train split, monitor val split).

The dataset stays in memory; augmentation runs on GPU so an epoch takes a few seconds.
Everything here is meant to be copied and modified by the agent.
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import NormalizedExport, SmallCNN

MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


from pool import load_pool


def augment(x_u8, mean_t, std_t, pad=4):
    x = x_u8.float().div_(255.0)
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    b = x.shape[0]
    side = 32 + 2 * pad
    oy = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    ys = oy[:, None] + torch.arange(32, device=x.device)[None, :]
    xs = ox[:, None] + torch.arange(32, device=x.device)[None, :]
    idx = (ys[:, :, None] * side + xs[:, None, :]).reshape(b, 1, 1024).expand(b, 3, 1024)
    x = torch.gather(x.view(b, 3, side * side), 2, idx).view(b, 3, 32, 32)
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    return (x - mean_t) / std_t


@torch.no_grad()
def evaluate(model, x_u8, y, mean_t, std_t, batch_size=512, device="cuda"):
    model.eval()
    correct = 0
    loss = 0.0
    for i in range(0, len(x_u8), batch_size):
        xb = x_u8[i : i + batch_size].to(device).float().div_(255.0)
        xb = (xb - mean_t) / std_t
        yb = y[i : i + batch_size].to(device)
        logits = model(xb)
        loss += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
    model.train()
    return loss / len(y), correct / len(y)


def export_torchscript(model, out_path, mean, std):
    model = NormalizedExport(model, mean, std).cpu().eval()
    example = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
        traced.save(str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data")
    ap.add_argument("--out-dir", default="/out")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--val-per-class", type=int, default=None)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="internal validation interval in optimizer steps, 0 = every epoch")
    ap.add_argument("--select", choices=["loss", "acc", "last"], default="loss")
    ap.add_argument("--patience", type=int, default=0,
                    help="early stop after this many non-improving checks, 0 = off")
    args = ap.parse_args()
    if min(args.epochs, args.batch_size) < 1 or min(args.eval_every, args.patience) < 0:
        ap.error("epochs/batch must be positive. Intervals must be nonnegative.")
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_x, train_y, val_x, val_y = load_pool(
        args.data_dir, out_dir, args.val_per_class, args.split_seed)
    train_x, train_y = train_x.to(device), train_y.to(device)
    mean_t = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    model = SmallCNN(num_classes=100).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"device={device} params={n_params} train={len(train_x)} val={len(val_x)}")

    rule = args.select if len(val_y) else "last"
    if rule == "last" and args.patience:
        ap.error("patience requires internal validation and --select loss or acc")
    step = stale = checks = 0
    best = float("inf")
    selected = None
    stop = False
    t_start = time.time()
    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","step","train_loss","train_acc","val_loss","val_acc","selected","seconds"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            perm = torch.randperm(len(train_x), device=device)
            total_loss = 0.0
            total_correct = 0
            for i in range(0, len(train_x), args.batch_size):
                idx = perm[i : i + args.batch_size]
                xb = augment(train_x[idx], mean_t, std_t)
                yb = train_y[idx]
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += loss.item() * len(idx)
                total_correct += (logits.argmax(1) == yb).sum().item()
                step += 1
                last_batch = i + len(idx) == len(train_x)
                final = last_batch and epoch == args.epochs
                check = (step % args.eval_every == 0) if args.eval_every else last_batch
                if not (final or (check and len(val_y))):
                    continue
                loss_v = acc_v = None
                take = final and rule == "last"
                if len(val_y):
                    loss_v, acc_v = evaluate(model, val_x, val_y, mean_t, std_t, device=device)
                    checks += 1
                    if not math.isfinite(loss_v):
                        raise ValueError("non-finite validation loss")
                    if rule != "last":
                        metric = loss_v if rule == "loss" else -acc_v
                        take = metric < best
                        best = min(best, metric)
                        stale = 0 if take else stale + 1
                        stop = bool(args.patience and stale >= args.patience)
                if take:
                    selected = dict(selected_step=step, selected_epoch=epoch,
                                    internal_loss=loss_v, internal_acc=acc_v)
                    torch.save(dict(state_dict=model.state_dict(), config=vars(args),
                                    mean=MEAN, std=STD, **selected), out_dir / "checkpoint.pt")
                seen = i + len(idx)
                writer.writerow([epoch, step, total_loss/seen, total_correct/seen, loss_v,
                                 acc_v, int(take), round(time.time()-t0, 3)])
                f.flush()
                print(f"epoch={epoch} step={step} internal_loss={loss_v} internal_acc={acc_v} saved={take}")
                if stop:
                    break
            if stop:
                break
    metrics = dict(**selected, epochs=epoch, optimizer_steps=step, params=n_params,
                   internal_checks=checks, selection_rule=rule, seed=args.seed,
                   train_seconds=round(time.time()-t_start, 3), config=vars(args))
    ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.cpu().load_state_dict(ckpt["state_dict"])
    export_torchscript(model, out_dir / "model.ts", MEAN, STD)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"exported step={selected['selected_step']} / {step}, internal checks={checks}")


if __name__ == "__main__":
    main()
