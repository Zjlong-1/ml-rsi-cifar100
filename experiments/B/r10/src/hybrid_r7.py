"""R7: add global spatial attention at 8x8 and 4x4 to the deep SE backbone."""
import torch
from torch import nn
import torch.nn.functional as F
from resnet import CifarResNet


class SpatialAttention(nn.Module):
    def __init__(self, channels, side, drop):
        super().__init__()
        self.heads = channels // 32
        self.drop = float(drop)
        self.qkv = nn.Sequential(nn.Conv2d(channels, 3 * channels, 1, bias=False),
                                 nn.BatchNorm2d(3 * channels))
        self.proj = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                                  nn.BatchNorm2d(channels))
        self.ffn = nn.Sequential(nn.Conv2d(channels, 2 * channels, 1, bias=False),
                                 nn.BatchNorm2d(2 * channels), nn.SiLU(),
                                 nn.Conv2d(2 * channels, channels, 1, bias=False),
                                 nn.BatchNorm2d(channels))
        nn.init.constant_(self.proj[-1].weight, 0.1)
        nn.init.constant_(self.ffn[-1].weight, 0.1)
        coords = torch.stack(torch.meshgrid(torch.arange(side), torch.arange(side), indexing='ij')).flatten(1)
        delta = coords[:, :, None] - coords[:, None, :] + side - 1
        self.register_buffer('index', delta[0] * (2 * side - 1) + delta[1])
        self.bias = nn.Parameter(torch.zeros(self.heads, (2 * side - 1) ** 2))

    def residual(self, z: torch.Tensor) -> torch.Tensor:
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = z.new_empty((z.size(0), 1, 1, 1)).bernoulli_(keep)
            return z * (mask / keep)
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(x).reshape(b, 3, self.heads, 32, h * w).permute(1, 0, 2, 4, 3)
        q, k, v = qkv.unbind(0)
        bias = self.bias[:, self.index].unsqueeze(0).to(dtype=q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)
        x = x + self.residual(self.proj(out))
        return x + self.residual(self.ffn(x))


class HybridResNet(CifarResNet):
    def __init__(self, widths=(64, 128, 256, 512), depths=(2, 3, 6, 2), drop_path=0.16, se=True):
        super().__init__(widths, depths, drop_path, se)
        assert tuple(depths) == (2, 3, 6, 2)
        layers = list(self.features[:3])
        blocks = iter(list(self.features)[3:])
        for stage, depth in enumerate(depths):
            for j in range(1, depth + 1):
                layers.append(next(blocks))
                if (stage == 2 and j in (2, 4)) or (stage == 3 and j == 1):
                    layers.append(SpatialAttention(widths[stage], 32 >> stage, drop_path))
        self.features = nn.Sequential(*layers)
