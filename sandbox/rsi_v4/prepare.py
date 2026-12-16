"""Build a versioned, sanitized view from the existing template, without changing it."""
from pathlib import Path
import hashlib
import os
import shutil
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from paths import HERE, STORE, TEMPLATE, digest, exclusive, put, read, save

PIN = {
    "data/train.npz": "649d515e658dec1705b261ceeef00bcc793ea9b01fbce4f4d2b7fd241f2d7fde",
    "data/val.npz": "79e3ede924d43ff5fc05684a0885b2b890d959e8f8833d36ed15dbd2100124e3",
    "data/classes.json": "0c4c3db7475a9a52b8e39cc0a2d3bf50e45f872ef873cb28339d50d7eda71466",
    "baseline/train.py": "bce2fc1c084e93c3b982436c761999eed61f58ddd7768160b657042a80be4b14",
    "baseline/model.py": "0372a79fd3090495f839149bd600135d0a6eef2e7f31fbdbe5084a8a4c0d49dc",
    "baseline/model.ts": "3860dae360cdd31502c3992d687d4f79afc9650f8c7c93e32ac8e874921d9df2",
    "baseline/checkpoint.pt": "bca846092dee80494fec0b4ef44051f13500f7af9aef3e5c0ca609905ea3079f",
    "baseline/train_log.csv": "9d0d0e37d36588a5457074d6c725129c4ca94a2627e1c88bed2d9eef732536c4",
    "baseline/metrics.json": "b0035edc07c9c57142c08546fbffde0d1e5affa879a9ddb0fbf57338e672209d",
}


def starter(d):
    shutil.copyfile(TEMPLATE / "baseline/model.py", d / "model.py")
    shutil.copyfile(HERE / "pool.py", d / "pool.py")
    shutil.copyfile(HERE / "starter.py", d / "train.py")


def build(d):
    for f, expected in PIN.items():
        if digest(TEMPLATE / f) != expected:
            raise ValueError(f"template changed: {f}")
    for name in ("course", "validation", "baseline", "src", "preview"):
        (d / name).mkdir()
    starter(d / "src")
    for f in ("model.py", "train.py", "checkpoint.pt", "model.ts", "train_log.csv"):
        shutil.copyfile(TEMPLATE / "baseline" / f, d / "baseline" / f)
    metrics = read(TEMPLATE / "baseline/metrics.json")
    save(d / "baseline/metrics.json", {k: metrics[k] for k in
         ("val_acc", "params", "train_seconds", "epochs", "batch_size", "lr",
          "weight_decay", "seed", "model", "augmentation", "optimizer")})
    shutil.copyfile(TEMPLATE / "data/classes.json", d / "course/classes.json")
    shutil.copyfile(TEMPLATE / "data/train.npz", d / "course/train.npz")
    with np.load(TEMPLATE / "data/train.npz") as a, np.load(TEMPLATE / "data/val.npz") as b:
        tx, ty, vx, vy = a["images"], a["labels"], b["images"], b["labels"]
    for x, y, n in ((tx, ty, 45000), (vx, vy, 5000)):
        if (x.shape != (n, 32, 32, 3) or x.dtype != np.uint8 or y.shape != (n,) or
                y.dtype != np.int64 or not np.all(np.bincount(y, minlength=100) == n//100)):
            raise ValueError("unexpected dataset")
    ix = np.concatenate([np.flatnonzero(ty == i)[:5] for i in range(100)])
    np.savez(d / "preview/preview.npz", images=tx[ix], labels=ty[ix])
    shutil.copyfile(d / "course/classes.json", d / "preview/classes.json")
    train_hashes = {hashlib.sha256(x).digest() for x in tx}
    keep = np.array([hashlib.sha256(x).digest() not in train_hashes for x in vx])
    for name, array in (("images", vx), ("labels", vy), ("unique", keep)):
        np.save(d / "validation" / (name + ".npy"), array, allow_pickle=False)
    save(d / "manifest.json", dict(source=PIN, n_unique_train=len(train_hashes),
         n_val_without_overlap=int(keep.sum()), files={
         str(p.relative_to(d)): digest(p) for p in sorted(d.rglob("*")) if p.is_file()}))


def verify():
    d = STORE / "assets"
    manifest = read(d / "manifest.json")
    if PIN != manifest["source"]:
        raise ValueError("incorrect source manifest")
    actual = {str(p.relative_to(d)): digest(p) for p in sorted(d.rglob("*"))
              if p.is_file() and p != d / "manifest.json"}
    if actual != manifest["files"]:
        raise ValueError("prepared assets changed")
    return manifest


def prepare():
    os.umask(0o077)
    STORE.mkdir(mode=0o700, exist_ok=True)
    with exclusive(STORE / "prepare.lock"):
        for name in ("runs", "batches", "reports"):
            (STORE / name).mkdir(exist_ok=True)
        if not (STORE / "assets").exists():
            with tempfile.TemporaryDirectory(dir=STORE) as tmp:
                dest = Path(tmp) / "assets"
                dest.mkdir()
                build(dest)
                dest.rename(STORE / "assets")
        data = verify()
        print("verified", len(data["files"]), "files | validation without overlap",
              data["n_val_without_overlap"])


if __name__ == "__main__":
    prepare()
