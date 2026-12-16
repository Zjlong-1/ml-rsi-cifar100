from pathlib import Path
import torch
from torch import nn
from se34 import make_net

FIRST_EXIT = 0.80
PAIR_EXIT = 0.55


def load_ema(r):
    state = torch.load(Path('runs') / f'r{r}' / 'ema.pt', map_location='cpu', weights_only=True)
    assert int(state['epoch']) == {5: 295, 6: 285}[r]
    net = make_net()
    net.load_state_dict(state['state_dict'], strict=True)
    return net.eval().requires_grad_(False)


class GatedPair(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b
        self.first_exit = FIRST_EXIT
        self.pair_exit = PAIR_EXIT

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first = self.a(x)
        i = torch.nonzero(first.softmax(1).amax(1) < self.first_exit).flatten()
        if i.numel() == 0:
            return first
        u = x.index_select(0, i)
        pair = (first.index_select(0, i) + self.b(u.flip(3))) * 0.5
        j = torch.nonzero(pair.softmax(1).amax(1) < self.pair_exit).flatten()
        if j.numel() > 0:
            v = u.index_select(0, j)
            extra = (self.a(v.flip(3)) + self.b(v)) * 0.5
            refined = (pair.index_select(0, j) + extra) * 0.5
            pair = pair.index_copy(0, j, refined)
        return first.index_copy(0, i, pair)


def compile_pair():
    a = trace_view(load_ema(5), False)
    b = trace_view(load_ema(6), False)
    return torch.jit.freeze(torch.jit.script(GatedPair(a, b).eval()))


def reference(a, af, b, bf):
    pair = (a + bf) * 0.5
    both = (pair + (af + b) * 0.5) * 0.5
    second = a.softmax(1).amax(1) < FIRST_EXIT
    fourth = second & (pair.softmax(1).amax(1) < PAIR_EXIT)
    out = torch.where(second[:, None], pair, a)
    return torch.where(fourth[:, None], both, out), second, fourth


def trace_view(net, flip=False):
    # Freeze only after scripting the conditional parent module.
    from se20 import Deploy
    view = Deploy(net.cpu().to(memory_format=torch.channels_last), flip).eval()
    return torch.jit.trace(view, torch.rand(2, 3, 32, 32), check_trace=False)
