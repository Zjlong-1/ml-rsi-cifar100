import torch
from torch import nn
import torch.nn.functional as F


class SAMStep:
    """SAM with a shared stochastic-depth mask and one BN update per batch."""
    def __init__(self, net, rho=0.10):
        self.net = net
        self.rho = float(rho)
        self.params = [p for p in net.parameters() if p.requires_grad]
        self.backup = [torch.empty_like(p) for p in self.params]
        self.bn = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d) and m.track_running_stats]
        self.device = self.params[0].device

    @torch.no_grad()
    def perturb(self):
        grads = [p.grad for p in self.params]
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        scale = self.rho / (norm + 1e-12)
        torch._foreach_copy_(self.backup, self.params)
        torch._foreach_mul_(grads, scale)
        torch._foreach_add_(self.params, grads)
        for m in self.bn:
            m.track_running_stats = False

    @torch.no_grad()
    def restore(self):
        torch._foreach_copy_(self.params, self.backup)
        for m in self.bn:
            m.track_running_stats = True

    def gradient(self, x, target, opt, smoothing):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = self.net(x)
        logits = logits.float()
        loss = F.cross_entropy(logits, target, label_smoothing=smoothing)
        loss.backward()
        return logits.detach(), loss.detach()

    def __call__(self, x, target, opt, smoothing):
        rng = torch.cuda.get_rng_state(self.device) if x.is_cuda else torch.get_rng_state()
        logits, loss = self.gradient(x, target, opt, smoothing)
        self.perturb()
        try:
            if x.is_cuda:
                torch.cuda.set_rng_state(rng, self.device)
            else:
                torch.set_rng_state(rng)
            self.gradient(x, target, opt, smoothing)
        finally:
            self.restore()
        opt.step()
        return logits, loss


class FlipAverage(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        both = torch.cat((x, x.flip([3])), dim=0)
        a, b = self.net(both).float().chunk(2, dim=0)
        return (a + b) * 0.5
