import math
import torch
import torch.nn.functional as F
from round1 import augment


@torch.no_grad()
def geometry(x):
    n, d = len(x), x.device
    shape = (n, 1, 1)
    op = torch.randint(10, shape, device=d)
    m = torch.rand(shape, device=d) * 2 - 1
    angle = m * (op < 2) * (math.pi / 6)
    c, s = angle.cos(), angle.sin()
    axis = torch.arange(32, device=d, dtype=torch.float32) - 15.5
    u, v = axis[None, None, :], axis[None, :, None]
    gx = c * u + (s + 0.30 * m * (op == 2)) * v + 6 * m * (op == 4)
    gy = c * v + (-s + 0.30 * m * (op == 3)) * u + 6 * m * (op == 5)
    grid = torch.stack((gx, gy), dim=-1) / 15.5
    return F.grid_sample(x, grid, mode='nearest', padding_mode='reflection', align_corners=True)


@torch.no_grad()
def photometric(x):
    n, d = len(x), x.device
    shape = (n, 1, 1, 1)
    op = torch.randint(10, shape, device=d)
    m = (torch.rand(shape, device=d) * 2 - 1) * 0.85
    gray = 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    z = torch.where(op == 1, x * (1 + m), x)
    z = torch.where(op == 2, x + m * (x - gray), z)
    z = torch.where(op == 3, x + m * (x - gray.mean((2, 3), keepdim=True)), z)
    z = torch.where(op == 4, x + m * (x - blur), z)
    threshold = 0.2 + 0.8 * torch.rand(shape, device=d)
    z = torch.where((op == 5) & (x >= threshold), 1 - x, z)
    q = (x * 255).round().long().clamp_(0, 255)
    bits = torch.randint(1, 5, shape, device=d)
    z = torch.where(op == 6, ((q >> bits) << bits).float() / 255, z)
    lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
    z = torch.where((op == 7) & (hi > lo), (x - lo) / (hi - lo).clamp_min(1e-6), z)
    q = q.flatten(2)
    hist = torch.zeros(n, 3, 256, device=d, dtype=torch.int32)
    hist.scatter_add_(2, q, torch.ones_like(q, dtype=torch.int32))
    cdf = hist.cumsum(2, dtype=torch.int32)
    first = cdf.gather(2, q.amin(2, keepdim=True))
    eq = (cdf.gather(2, q) - first) / (1024 - first).clamp_min(1)
    eq = torch.where(first < 1024, eq, x.flatten(2)).reshape_as(x)
    z = torch.where(op == 8, eq, z)
    return z.clamp_(0, 1)


@torch.no_grad()
def blend(x, y, cutout, p_mix):
    n, d = len(x), x.device
    shape = (n, 1, 1, 1)
    mixed = torch.rand(shape, device=d) < p_mix
    side = (32 * torch.rand(shape, device=d).sqrt()).round().long().clamp_min_(1)
    side = torch.where(mixed, side, cutout)
    cy, cx = torch.randint(32, (2, n, 1, 1, 1), device=d)
    top, left = cy - side // 2, cx - side // 2
    row = torch.arange(32, device=d).view(1, 1, 32, 1)
    col = row.transpose(2, 3)
    mask = (row >= top) & (row < top + side) & (col >= left) & (col < left + side)
    perm = torch.randperm(n, device=d)
    patch = x.index_select(0, perm) * mixed
    x = torch.where(mask, patch, x)
    frac = (mask & mixed).float().mean((2, 3))
    target = torch.zeros(n, 100, device=d).scatter_(1, y[:, None], 1.0)
    target.lerp_(target.index_select(0, perm), frac)
    return x.contiguous(memory_format=torch.channels_last), target, ~mixed.flatten()


@torch.no_grad()
def strong_batch(padded, ids, yb, mean, std, cutout, p_mix):
    x = augment(padded, ids, cutout=0)
    x = (x * std + mean).clamp_(0, 1)
    x = photometric(geometry(x))
    return blend((x - mean) / std, yb, cutout, p_mix)
