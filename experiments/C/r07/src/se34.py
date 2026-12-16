import torch
from torch import nn
from se20 import conv_bn, Residual


class DropPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.multiplier = None

    def forward(self, gate):
        if not self.training:
            return gate
        if self.multiplier is None or self.multiplier.size(0) != gate.size(0):
            raise RuntimeError('Draw stochastic depth masks before the ASAM step')
        return gate * self.multiplier.to(dtype=gate.dtype)


class PathSampler:
    def __init__(self, net, max_drop):
        if not 0 <= max_drop < 1:
            raise ValueError('drop-path must be in [0,1)')
        self.layers = [m for m in net.modules() if isinstance(m, DropPath)]
        self.keep = torch.linspace(1.0, 1.0 - max_drop, len(self.layers), device=next(net.parameters()).device).view(-1, 1, 1)

    @torch.no_grad()
    def draw(self, batch_size):
        # Both ASAM passes use exactly the same per-example residual paths.
        u = torch.rand(len(self.layers), batch_size, 1, device=self.keep.device)
        masks = (u < self.keep).float() / self.keep
        for layer, mask in zip(self.layers, masks.unbind(0)):
            layer.multiplier = mask


def make_net():
    c = 64
    layers = [conv_bn(3, c), nn.SiLU()]
    for w, depth in zip((64, 128, 256, 512), (3, 4, 6, 3)):
        for _ in range(depth):
            stride = 1 if c == w else 2
            block = Residual(c, w, stride)
            if stride == 1:
                # Multiplying the SE gate by a scalar masks the whole branch.
                block.gate.add_module('drop_path', DropPath())
            layers.append(block)
            c = w
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 100)])
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    return net
