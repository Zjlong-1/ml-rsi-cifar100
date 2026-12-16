import math
import numpy as np
import torch
import torch.nn.functional as F


class CifarAugment:
    def __init__(self, images, labels, mean, std, seed=0):
        self.x = images.float().div_(255).contiguous()
        self.y = F.one_hot(labels.long(), 100).float()
        self.device = images.device
        self.mean = torch.as_tensor(mean, device=self.device).float().reshape(1, 3, 1, 1)
        self.std = torch.as_tensor(std, device=self.device).float().reshape(1, 3, 1, 1)
        self.rng = np.random.default_rng(seed)
        self.axis = torch.arange(32, device=self.device)
        a = self.axis.float() - 15.5
        self.v, self.u = torch.meshgrid(a, a, indexing='ij')

    def spatial(self, x, strength):
        n = len(x)
        r = torch.rand((6, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1., 1.)
        dx = (r[1] * 9).floor() - 4
        dy = (r[2] * 9).floor() - 4
        op = (r[3] * 8).floor()
        angle = (r[4] * 2 - 1) * (math.pi / 10) * strength * (op < 2)
        shear = (r[5] * 2 - 1) * 0.22 * strength
        c, s = angle.cos(), angle.sin()
        u = flip * self.u
        gx = c * u + (shear * (op == 2) - s) * self.v + dx
        gy = (s + shear * (op == 3)) * u + c * self.v + dy
        grid = torch.stack((gx, gy), dim=-1).div_(15.5)
        return F.grid_sample(x, grid, mode='nearest', padding_mode='reflection', align_corners=True)

    def color(self, x, strength):
        r = torch.rand((4, len(x), 1, 1, 1), device=self.device)
        op = torch.where(r[0] < strength, (r[1] * 16).floor(), 16.)
        amp = (r[2] * 2 - 1) * 0.55 * strength
        gray = x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
        contrast = gray.mean((2, 3), keepdim=True)
        anchor = torch.where(op < 3, 0., torch.where(op < 6, contrast, gray))
        z = torch.where(op < 9, x + amp * (x - anchor), x)
        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        z = torch.where((op == 9) & (hi > lo), (x - lo) / (hi - lo).clamp_min(1e-5), z)
        z = torch.where((op == 10) & (x > 0.48 + 0.42 * r[3]), 1 - x, z)
        z = torch.where(op == 11, (x * 255 / 8).floor() * (8 / 255), z)
        z = torch.where(op == 12, 1 - x, z)
        return z.clamp_(0, 1)

    def __call__(self, idx, strength=1., cutmix=0.5, cutout=16):
        x, y = self.x[idx], self.y[idx]
        x = self.spatial(x, strength)
        if strength > 0:
            x = self.color(x, strength)
        x = (x - self.mean) / self.std
        p = self.rng.random()
        if p < strength * cutmix and len(idx) > 1:
            side = int(32 * math.sqrt(self.rng.random()))
            cy, cx = map(int, self.rng.integers(0, 32, size=2))
            t, l = cy - side // 2, cx - side // 2
            b, r = min(32, t + side), min(32, l + side)
            t, l = max(0, t), max(0, l)
            x[:, :, t:b, l:r] = x[:, :, t:b, l:r].roll(1, 0)
            area = (b - t) * (r - l) / 1024.
            y = y.lerp(y.roll(1, 0), area)
        elif p < strength and cutout > 0:
            centers = torch.randint(0, 32, (2, len(idx), 1, 1, 1), device=self.device)
            dx = self.axis.view(1, 1, 1, 32) - centers[0] + cutout // 2
            dy = self.axis.view(1, 1, 32, 1) - centers[1] + cutout // 2
            mask = (dx >= 0) & (dx < cutout) & (dy >= 0) & (dy < cutout)
            x.masked_fill_(mask, 0.)
        return x.contiguous(memory_format=torch.channels_last), y
