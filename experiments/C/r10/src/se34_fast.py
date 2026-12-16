"""Round 8 student. Spatial resolutions 16, 8, 4, 4; unchanged residual widths and depths."""
import torch
from torch import nn
from se20 import conv_bn
from se34 import make_net as original_net


def make_net():
    net = original_net()
    # Extract local features before packing all four spatial phases into channels.
    stem = nn.Sequential(conv_bn(3, 32), nn.SiLU(), nn.PixelUnshuffle(2), conv_bn(128, 64, 1))
    for m in stem.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    net[0] = stem
    # Keep the last stage at 4x4, with its original channel projection.
    transition = net[2 + 3 + 4 + 6]
    assert transition.body[0][0].stride == (2, 2)
    assert isinstance(transition.skip[0], nn.AvgPool2d)
    transition.body[0][0].stride = (1, 1)
    transition.skip[0] = nn.Identity()
    return net
