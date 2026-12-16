#!/bin/sh
set -eu
# Round 10: retain the six members of round 8, add a ResizeMix-trained hybrid.
# Reduce the adaptive margin to allow headroom for 10000-image CPU inference.
python -u src/fit_r10.py --out-dir /out --epochs 240 --batch-size 256 --depths 2 3 6 2 --drop-path 0.16 --lr 0.2 --weight-decay 0.0005 --warmup 5 --smoothing 0.03 --ema-decay 0.998 --seed 7 --split-seed 0 --val-per-class 0 --select last
python -u src/pack_r9.py --out-dir /out --margin 2.0
