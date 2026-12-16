import torch
from torch import nn


class ASAM:
    """Adaptive sharpness-aware perturbation for a dense network."""
    def __init__(self, net, rho=0.5, eta=0.01):
        if rho <= 0 or eta < 0:
            raise ValueError('Invalid ASAM radius or offset')
        self.rho, self.eta = rho, eta
        named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        self.weights = [p for n, p in named if n.endswith('weight')]
        self.params = self.weights + [p for n, p in named if not n.endswith('weight')]
        self.backup = [torch.empty_like(p) for p in self.params]
        self.bn = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d) and m.track_running_stats]

    @torch.no_grad()
    def perturb(self):
        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            raise RuntimeError('ASAM requires gradients for all trainable parameters')
        torch._foreach_copy_(self.backup, self.params)
        scales = torch._foreach_abs(self.weights)
        torch._foreach_add_(scales, self.eta)
        wg = grads[:len(scales)]
        torch._foreach_mul_(wg, scales)
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        torch._foreach_mul_(wg, scales)
        torch._foreach_mul_(grads, self.rho / norm.clamp_min(1e-12))
        torch._foreach_add_(self.params, grads)
        # Use batch statistics in both passes, update running statistics once.
        for layer in self.bn:
            layer.track_running_stats = False

    @torch.no_grad()
    def restore(self):
        torch._foreach_copy_(self.params, self.backup)
        for layer in self.bn:
            layer.track_running_stats = True
