"""Seven-member ensemble with FP16 storage for auxiliary convolution kernels."""
import argparse
import json
from pathlib import Path
import torch
from compact_r8 import load_compact
from pack_r6 import package


def checkpoints(out):
    return [Path(f'runs/r{i}/ema.pt') for i in (3,4,5,7,8)] + [out / 'ema.pt', Path('runs/r6/ema.pt')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='/out')
    parser.add_argument('--margin', type=float, default=2.5)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = Path(args.out_dir)
    paths = checkpoints(out)
    probe = torch.rand(13, 3, 32, 32, generator=torch.Generator().manual_seed(873))
    info = package(paths, out / 'model.ts', probe, args.margin, load_compact)
    for name in ('config.json', 'metrics.json'):
        path = out / name
        record = json.loads(path.read_text())
        record['new_member_parameters'] = record['parameters']
        record.update(info)
        record['ensemble'] = dict(prior=[str(p) for p in paths if p != out / 'ema.pt'], new_member='ema.pt', first_pass=[str(paths[0]), str(paths[-1])], margin=args.margin, full_pass='disagreement or mean top-two gap below margin, equal logits of all seven members and flips', normalization='per checkpoint', storage='FP32 gate members, FP16 auxiliary conv weights with >=32768 elements, FP32 inference')
        path.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
