"""Trusted controller utilities. Never import from a participant directory."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE = ROOT / "arena_v4"
VENV = ROOT / "envs" / "mlrsi-py312"
TEMPLATE = ROOT / "template"
MIB = 1024**2
MAX_MODEL = 300 * MIB


def safe_id(s):
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", s):
        raise ValueError("invalid identifier")
    return s


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def put(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def save(path, obj):
    put(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode())


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextlib.contextmanager
def exclusive(path):
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def code_hash():
    h = hashlib.sha256()
    for p in sorted(HERE.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()
