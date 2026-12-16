"""Replace the R2 branch with the hybrid backbone and retain the R3/R6 gate."""
import argparse
import json
from pathlib import Path
import torch
from hybrid_r7 import HybridResNet
from resnet import CifarResNet
from pack_r4 import Member
from pack_r6 import package


def load_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    architectures = {'CifarResNet': CifarResNet, 'HybridResNet': HybridResNet}
    cls = architectures[state.get('model_class', 'CifarResNet')]
    net = cls(**state['architecture'])
    net.load_state_dict(state['model'], strict=True)
    return Member(net, state['mean'], state['std']).eval().float().requires_grad_(False).to(memory_format=torch.channels_last)


def checkpoints(out):
    return [Path('runs/r3/ema.pt'), Path('runs/r4/ema.pt'), Path('runs/r5/ema.pt'), out / 'ema.pt', Path('runs/r6/ema.pt')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='/out')
    parser.add_argument('--margin', type=float, default=2.5)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = Path(args.out_dir)
    paths = checkpoints(out)
    probe = torch.rand(13, 3, 32, 32, generator=torch.Generator().manual_seed(873))
    info = package(paths, out / 'model.ts', probe, args.margin, load_checkpoint)
    for name in ('config.json', 'metrics.json'):
        path = out / name
        record = json.loads(path.read_text())
        record['new_member_parameters'] = record['parameters']
        record.update(info)
        record['ensemble'] = dict(prior=[str(p) for p in paths if p != out / 'ema.pt'], new_member='ema.pt', first_pass=[str(paths[0]), str(paths[-1])], margin=args.margin, full_pass='disagreement or mean top-two gap below margin, equal logits of all five members and flips', normalization='per checkpoint')
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
