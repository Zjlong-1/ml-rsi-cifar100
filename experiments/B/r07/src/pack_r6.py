"""Per-image conditional TTA to keep a larger ensemble within the CPU budget.
First checkpoint and newest checkpoint classify every image. For disagreement
or a small mean logit gap, evaluate all members in both orientations.
"""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from pack_r4 import load_member, LogitMean


class ConditionalMean(nn.Module):
    def __init__(self, members, margin):
        super().__init__()
        self.first = members[0]
        self.new = members[-1]
        self.others = LogitMean(members[1:-1])
        self.n = len(members)
        self.margin = float(margin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.first(x)
        b = self.new(x)
        coarse = (a + b) * 0.5
        top = coarse.topk(2, dim=1).values
        need = (a.argmax(1) != b.argmax(1)) | ((top[:, 0] - top[:, 1]) < self.margin)
        idx = torch.nonzero(need).flatten()
        if idx.numel() == 0:
            return coarse
        z = x.index_select(0, idx)
        f = z.flip([3])
        y = coarse.index_select(0, idx) * 2.0 + self.first(f) + self.new(f)
        u, v = self.others(torch.cat([z, f], 0)).chunk(2, dim=0)
        y = (y + (u + v) * float(self.n - 2)) / float(2 * self.n)
        return coarse.index_copy(0, idx, y)


@torch.inference_mode()
def package(paths, destination, probe, margin, member_loader=load_member):
    if len(paths) < 3 or len(set(Path(p).resolve() for p in paths)) != len(paths):
        raise ValueError('Expected at least three distinct checkpoints')
    members = [member_loader(p) for p in paths]
    parameters = sum(p.numel() for m in members for p in m.parameters())
    direct = [m(probe) for m in members]
    flipped = [m(probe.flip([3])) for m in members]
    coarse = (direct[0] + direct[-1]) * 0.5
    top = coarse.topk(2, dim=1).values
    need = (direct[0].argmax(1) != direct[-1].argmax(1)) | ((top[:, 0] - top[:, 1]) < margin)
    full = torch.stack(direct + flipped).mean(0)
    ref = torch.where(need[:, None], full, coarse)
    predictor = ConditionalMean(members, margin).eval()
    scripted = torch.jit.freeze(torch.jit.script(predictor))
    destination = Path(destination)
    temporary = destination.with_suffix('.pending')
    scripted.save(str(temporary))
    size = temporary.stat().st_size
    if size > 300 * 2**20:
        raise ValueError(f'Model too large: {size} bytes')
    saved = torch.jit.load(str(temporary), map_location='cpu').eval()
    logits = saved(probe)
    assert logits.shape == (len(probe), 100) and logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, ref, atol=5e-4, rtol=5e-4)
    maxerr = 0.0
    for mask in (need, ~need):
        ids = mask.nonzero().flatten()
        if ids.numel():
            i = int(ids[0])
            single = saved(probe[i:i+1])
            torch.testing.assert_close(single, logits[i:i+1], atol=5e-4, rtol=5e-4)
            maxerr = max(maxerr, (single-logits[i:i+1]).abs().max().item())
    temporary.replace(destination)
    return dict(parameters=parameters, ensemble_members=len(paths), model_mib=round(size / 2**20, 3), export_max_error=(ref-logits).abs().max().item(), single_image_max_error=maxerr, probe_full_count=int(need.sum()), probe_count=len(probe))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='/out')
    parser.add_argument('--prior', nargs='+', required=True)
    parser.add_argument('--margin', type=float, default=3.0)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = Path(args.out_dir)
    paths = [Path(p) for p in args.prior] + [out / 'ema.pt']
    probe = torch.rand(11, 3, 32, 32, generator=torch.Generator().manual_seed(873))
    info = package(paths, out / 'model.ts', probe, args.margin)
    for name in ('config.json', 'metrics.json'):
        path = out / name
        record = json.loads(path.read_text())
        record['new_member_parameters'] = record['parameters']
        record.update(info)
        record['ensemble'] = dict(prior=args.prior, new_member='ema.pt', first_pass=[args.prior[0], 'ema.pt'], margin=args.margin, full_pass='disagreement or mean top-two gap below margin, equal logits of all members and flips', normalization='per checkpoint')
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
