"""Round 10: diversify the hybrid ensemble with multi-scale ResizeMix.

The third identically trained hybrid did not improve outer accuracy
(85.54% to 85.50%). Standard CutMix crops partial objects without scale
variation. Replace half its events with whole-image donor patches, keeping
the total mixing probability, cutout frequency and strength schedule.
"""
import torch
import torch.nn.functional as F
from aug import CifarAugment


class MultiScaleAugment(CifarAugment):
    def __call__(self, idx, strength=1., cutmix=0.5, cutout=16):
        if len(idx) < 2 or self.rng.random() >= cutmix:
            return super().__call__(idx, strength, cutmix=0., cutout=cutout)
        if self.rng.random() < 0.5:
            return super().__call__(idx, strength, cutmix=1., cutout=0)
        x, y = super().__call__(idx, strength, cutmix=0., cutout=0)
        if self.rng.random() < strength:
            side = int(self.rng.integers(8, 26))
            top, left = map(int, self.rng.integers(0, 33-side, size=2))
            donor = F.interpolate(x.roll(1, 0), size=(side, side),
                                  mode='bilinear', align_corners=False)
            x[:, :, top:top+side, left:left+side] = donor
            y = y.lerp(y.roll(1, 0), side*side/1024.)
        return x.contiguous(memory_format=torch.channels_last), y
