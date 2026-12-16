"""Round 10. Preserve R7 exits, add R9 TTA on the difficult branch only.
On stressed preview the six-view average vs R7 in this branch had W/L
8/3 and 10/1 in the two orientations. The middle branch gave 3/0 and 1/3.
These are paired training-preview diagnostics, not independent validation.
"""
from pathlib import Path
import torch
from torch import nn
from se20 import MEAN, STD
from se34 import make_net


class HardFusion(nn.Module):
    def __init__(self, a, b, c):
        super().__init__()
        self.a, self.b, self.c = a, b, c
        self.register_buffer('mean', torch.tensor(MEAN).reshape(1,3,1,1))
        self.register_buffer('std', torch.tensor(STD).reshape(1,3,1,1))

    def route(self, image: torch.Tensor):
        x = ((image-self.mean)/self.std).contiguous(memory_format=torch.channels_last)
        out = self.a(x).float()
        ix = torch.nonzero(out.softmax(1).amax(1) < 0.80).flatten()
        if ix.numel() == 0:
            return out, ix, ix
        u = x.index_select(0, ix).contiguous(memory_format=torch.channels_last)
        v = u.flip(3)
        pair = (out.index_select(0, ix) + self.b(v)) * 0.5
        out.index_copy_(0, ix, pair)
        j = torch.nonzero(pair.softmax(1).amax(1) < 0.55).flatten()
        hard = ix.index_select(0, j)
        if j.numel() > 0:
            p = u.index_select(0, j).contiguous(memory_format=torch.channels_last)
            q = p.flip(3)
            old = pair.index_select(0, j) * 2.0 + self.a(q) + self.b(p)
            r, s = self.c(torch.cat((p,q), 0)).chunk(2, 0)
            out.index_copy_(0, hard, (old+r+s)/6.0)
        return out, ix, hard

    def forward(self, x: torch.Tensor):
        return self.route(x)[0]


@torch.no_grad()
def frozen_branch(r):
    state = torch.load(Path('runs') / f'r{r}' / 'ema.pt', map_location='cpu', weights_only=True)
    net = make_net()
    expected = set(net.state_dict())
    if set(state) != expected:
        options = [v for v in state.values() if isinstance(v,dict) and set(v)==expected]
        if len(options) != 1:
            raise ValueError(f'R{r} unexpected EMA keys {list(state)[:8]}')
        state = options[0]
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    sample = torch.zeros(2,3,32,32).contiguous(memory_format=torch.channels_last)
    return torch.jit.trace(net, sample, check_trace=False)


def build():
    return HardFusion(*(frozen_branch(r) for r in (5,6,9))).eval()


@torch.no_grad()
def compile_gate(gate):
    return torch.jit.freeze(torch.jit.script(gate))
