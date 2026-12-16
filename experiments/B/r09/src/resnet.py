import torch
from torch import nn


class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(),
                                nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean((2, 3)))
        return x * w[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout), ChannelGate(cout) if se else nn.Identity())
        if cin == cout and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.AvgPool2d(stride, stride),
                                      nn.Conv2d(cin, cout, 1, bias=False),
                                      nn.BatchNorm2d(cout))
        self.drop = float(drop)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        z = self.body(x)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = z.new_empty((z.size(0), 1, 1, 1)).bernoulli_(keep)
            z = z * (mask / keep)
        return self.act(self.skip(x) + z)


class CifarResNet(nn.Module):
    def __init__(self, widths=(64, 128, 256, 512), depths=(1, 2, 3, 2),
                 drop_path=0.10, se=True):
        super().__init__()
        assert len(widths) == len(depths) and min(depths) > 0
        cin = widths[0]
        layers = [nn.Conv2d(3, cin, 3, padding=1, bias=False),
                  nn.BatchNorm2d(cin), nn.SiLU(inplace=True)]
        i = 0
        for stage, (cout, num_blocks) in enumerate(zip(widths, depths)):
            for j in range(num_blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                rate = drop_path * i / max(1, sum(depths) - 1)
                layers.append(ResidualBlock(cin, cout, stride, rate, se))
                cin = cout
                i += 1
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(cin, 100)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


class Predictor(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.as_tensor(mean).float().reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.as_tensor(std).float().reshape(1, 3, 1, 1))

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        return self.model((x - self.mean) / self.std).float()


def export_model(model, mean, std):
    net = Predictor(model, mean, std).cpu().float().eval().to(memory_format=torch.channels_last)
    return torch.jit.freeze(torch.jit.script(net))
