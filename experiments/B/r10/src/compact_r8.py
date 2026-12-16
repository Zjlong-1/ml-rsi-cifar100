"""Store large convolution kernels in FP16 and compute logits in FP32 on CPU."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from pack_r7 import load_checkpoint


class StoredConv(nn.Module):
    __constants__ = ['stride', 'padding', 'dilation', 'groups']

    def __init__(self, conv):
        super().__init__()
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.weight = nn.Parameter(conv.weight.detach().half(), requires_grad=False)
        self.bias = conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight.to(dtype=x.dtype), self.bias, self.stride,
                        self.padding, self.dilation, self.groups)


def compact(module):
    for name, layer in list(module.named_children()):
        if isinstance(layer, nn.Conv2d) and layer.weight.numel() >= 32768 and layer.padding_mode == 'zeros':
            setattr(module, name, StoredConv(layer))
        else:
            compact(layer)
    return module.eval()


def load_compact(path):
    member = load_checkpoint(path)
    if Path(path).parent.name in ('r3', 'r6'):
        return member
    return compact(member)
