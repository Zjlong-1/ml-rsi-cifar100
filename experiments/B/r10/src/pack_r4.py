"""Equal-logit ensemble of independently trained EMA checkpoints."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from resnet import CifarResNet
from sam_r2 import FlipAverage


class Member(nn.Module):
    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer('mean', mean.float().view(1, 3, 1, 1))
        self.register_buffer('std', std.float().view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        return self.net(z).float()


class LogitMean(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = torch.jit.annotate(list[torch.Tensor], [])
        for member in self.members:
            outputs.append(member(x))
        return torch.stack(outputs, dim=0).mean(dim=0)


def load_member(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    net = CifarResNet(**state['architecture'])
    net.load_state_dict(state['model'], strict=True)
    return Member(net, state['mean'], state['std']).eval().requires_grad_(False)


@torch.inference_mode()
def package(paths, destination, probe):
    if not paths:
        raise ValueError('Missing ensemble checkpoints')
    members = [load_member(path) for path in paths]
    parameters = sum(p.numel() for member in members for p in member.parameters())
    ref = torch.stack([FlipAverage(member).eval()(probe) for member in members]).mean(0)
    predictor = FlipAverage(LogitMean(members)).eval()
    scripted = torch.jit.freeze(torch.jit.script(predictor))
    destination = Path(destination)
    temporary = destination.with_suffix('.pending')
    scripted.save(str(temporary))
    size = temporary.stat().st_size
    if size > 300 * 2**20:
        raise ValueError(f'Model too large: {size} bytes')
    saved = torch.jit.load(str(temporary), map_location='cpu').eval()
    logits = saved(probe)
    single = saved(probe[:1])
    assert logits.shape == (len(probe), 100) and logits.dtype == torch.float32
    assert torch.isfinite(logits).all() and torch.isfinite(single).all()
    torch.testing.assert_close(logits, ref, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(single, logits[:1], atol=5e-4, rtol=5e-4)
    temporary.replace(destination)
    return dict(parameters=parameters, ensemble_members=len(paths),
                model_mib=round(size / 2**20, 3),
                export_max_error=(ref-logits).abs().max().item(),
                single_image_max_error=(single-logits[:1]).abs().max().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='/out')
    parser.add_argument('--prior', nargs='+', required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = Path(args.out_dir)
    paths = [Path(p) for p in args.prior] + [out / 'ema.pt']
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError('Duplicate ensemble member')
    probe = torch.rand(11, 3, 32, 32, generator=torch.Generator().manual_seed(873))
    info = package(paths, out / 'model.ts', probe)
    for name in ('config.json', 'metrics.json'):
        path = out / name
        record = json.loads(path.read_text())
        record['new_member_parameters'] = record['parameters']
        record.update(info)
        record['ensemble'] = dict(prior=args.prior, new_member='ema.pt',
                                  weighting='equal logits', tta='identity and horizontal flip',
                                  normalization='per checkpoint')
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
