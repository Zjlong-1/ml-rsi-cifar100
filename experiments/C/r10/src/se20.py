import torch
from torch import nn
import torch.nn.functional as F

MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


def conv_bn(cin, cout, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout))


class Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(conv_bn(cin, cout, 3, stride), nn.SiLU(), conv_bn(cout, cout))
        self.skip = nn.Sequential(nn.AvgPool2d(2), conv_bn(cin, cout, 1)) if stride == 2 else nn.Identity()
        h = max(16, cout // 8)
        self.gate = nn.Sequential(nn.Linear(cout, h), nn.SiLU(), nn.Linear(h, cout), nn.Sigmoid())

    def forward(self, x):
        y = self.body(x)
        scale = self.gate(y.mean((2, 3)))[:, :, None, None]
        return F.silu(self.skip(x) + y * scale)


def make_net():
    c = 64
    layers = [conv_bn(3, c), nn.SiLU()]
    for w, depth in zip((64, 128, 256, 512), (2, 2, 3, 2)):
        for _ in range(depth):
            layers.append(Residual(c, w, 1 if c == w else 2))
            c = w
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 100)])
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    return net


class Deploy(nn.Module):
    def __init__(self, net, flip):
        super().__init__()
        self.net = net
        self.flip = flip
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        if self.flip:
            x = torch.cat((x, x.flip(3)), 0)
        z = self.net(x.contiguous(memory_format=torch.channels_last))
        if self.flip:
            a, b = z.chunk(2, 0)
            z = (a + b) * 0.5
        return z.float()


@torch.no_grad()
def compile_net(net, flip):
    deployed = Deploy(net.cpu().to(memory_format=torch.channels_last), flip).eval()
    traced = torch.jit.trace(deployed, torch.rand(2, 3, 32, 32), check_trace=False)
    return torch.jit.freeze(traced)
