"""Offline training and validation. No user-supplied Python runs on the host."""
import contextlib
import fcntl
import policy
import math
import os
from pathlib import Path
import selectors
import stat
import struct
import subprocess
import tempfile
import time
import uuid

import numpy as np

from paths import HERE, MAX_MODEL, MIB, STORE, VENV, exclusive, read


@contextlib.contextmanager
def queued_gpu():
    # Hold the shared dispatch lock for the entire GPU job, even if more cards free up.
    with contextlib.ExitStack() as stack:
        with open(STORE / "dispatch.lock", "a") as turn:
            fcntl.flock(turn, fcntl.LOCK_EX)
            while True:
                try:
                    card = stack.enter_context(gpu())
                    break
                except BlockingIOError:
                    time.sleep(5)
            yield card


@contextlib.contextmanager
def gpu():
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,uuid,name",
         "--format=csv,noheader,nounits"], text=True, timeout=10)
    cards = [tuple(x.strip() for x in row.split(",")) for row in info.splitlines()]
    for idx, mem, use, key, name in sorted(cards, key=lambda r: int(r[1])):
        if "RTX 3090" not in name or int(mem) > 256 or int(use) > 5:
            continue
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(exclusive(STORE / f"gpu-{int(idx)}.lock"))
            except BlockingIOError:
                continue
            yield (int(idx), key, int(mem), int(use))
            return
    raise BlockingIOError("没有空闲的 3090")


def device_minor(key):
    # nvidia-smi enumerates by bus order. Device nodes use driver-assigned minors.
    found = []
    for path in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        data = dict((a.strip(), b.strip()) for a, _, b in
                    (line.partition(":") for line in path.read_text().splitlines()))
        if data.get("GPU UUID") == key:
            found.append(int(data["Device Minor"]))
    if len(found) != 1:
        raise RuntimeError("GPU UUID missing or ambiguous")
    minor = found[0]
    info = Path(f"/dev/nvidia{minor}").stat()
    if not stat.S_ISCHR(info.st_mode) or os.minor(info.st_rdev) != minor:
        raise RuntimeError("GPU device mismatch")
    return minor


def base(card=None):
    cmd = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--new-session",
           "--die-with-parent", "--clearenv", "--hostname", "lab"]
    for p in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache",
              "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime"):
        if Path(p).exists():
            cmd.extend(["--ro-bind", p, p])
    runtime = Path(os.readlink(VENV / "bin/python")).parent.parent
    if not runtime.is_absolute() or not runtime.is_dir():
        raise RuntimeError("unexpected venv runtime")
    cmd += ["--ro-bind", runtime.resolve(), runtime, "--ro-bind", VENV, "/opt/env",
            "--proc", "/proc", "--dev", "/dev", "--size", str(2**30),
            "--tmpfs", "/dev/shm", "--size", str(2**31), "--tmpfs", "/tmp"]
    env = dict(PATH="/opt/env/bin:/usr/bin:/bin", HOME="/tmp/home", USER="agent",
               LANG="C.UTF-8", LC_ALL="C.UTF-8", TMPDIR="/tmp", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", VIRTUAL_ENV="/opt/env",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    if card:
        idx = device_minor(card[1])
        for name in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", f"nvidia{idx}"):
            p = "/dev/" + name
            if Path(p).exists():
                cmd += ["--dev-bind", p, p]
        cmd += ["--ro-bind", "/sys/devices", "/sys/devices",
                "--ro-bind", "/sys/bus/pci", "/sys/bus/pci"]
        # Only one physical device is mounted. CUDA numbers it zero in this namespace.
        env["CUDA_VISIBLE_DEVICES"] = "0"
    for k, v in env.items():
        cmd += ["--setenv", k, v]
    return cmd + ["--dir", "/tmp/home"]


def bounded(cmd, seconds, binary=False, monitor=None):
    unit = "rsi-" + uuid.uuid4().hex
    args = ["systemd-run", "--user", "--quiet", "--wait", "--pipe", "--collect",
            "--unit", unit, "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0",
            "-p", "TasksMax=256", "-p", "CPUQuota=400%", "-p", "LimitCORE=0",
            "-p", "LimitFSIZE=2147483648", "-p", "TimeoutStopSec=2",
            "--", *cmd]
    if seconds is not None:
        args[args.index("--"):args.index("--")] = ["-p", f"RuntimeMaxSec={int(seconds)}"]
    # systemd-run may interpret shell variables unless expansion is disabled.
    args.insert(2, "--expand-environment=no")
    start = time.monotonic()
    cap = 65536 if binary else 32000
    out = bytearray()
    errors = bytearray()
    fault = None
    next_check = start + 2
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE if binary else subprocess.STDOUT) as proc:
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ, out)
            if binary:
                sel.register(proc.stderr, selectors.EVENT_READ, errors)
            try:
                while sel.get_map():
                    now = time.monotonic()
                    if seconds is not None and now - start > seconds + 6:
                        fault = "执行超时"
                        break
                    if monitor and now >= next_check:
                        if not monitor():
                            fault = "工作区超额，请清理 runs/ 下不再需要的文件"
                            break
                        next_check = now + 2
                    for k, _ in sel.select(timeout=0.5):
                        block = os.read(k.fd, 65536)
                        if not block:
                            sel.unregister(k.fileobj)
                            continue
                        target = k.data
                        target.extend(block)
                        if binary and len(target) > cap:
                            fault = "评测输出超限"
                            break
                        if len(target) > cap:
                            del target[:-cap]
                    if fault:
                        break
                if not fault:
                    proc.wait(timeout=6)
            finally:
                if proc.poll() is None:
                    subprocess.run(["systemctl", "--user", "stop", unit],
                                   capture_output=True, timeout=12)
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
    return (proc.returncode if not fault else 124, bytes(out),
            round(time.monotonic() - start, 3), fault or "")


def usage_ok(work, limit, output=None):
    # du does not follow symlinks. Bound both storage and the number of small files.
    for flag, n in [("-sB1", limit * 2**30), ("--inodes", 40000)]:
        p = subprocess.run(["du", "-sx", flag, work, *([output] if output else [])],
                           capture_output=True, timeout=10)
        if not p.stdout or sum(int(row.split()[0]) for row in p.stdout.splitlines()) > n:
            return False
    return True


def execute(run, s, script, card, seconds, output=None):
    work = run / "work"
    data = s["mode"] if card else "preview"
    cmd = base(card) + [
        "--ro-bind", STORE / "assets" / data, "/data",
        "--ro-bind", STORE / "assets/baseline", "/baseline",
        "--ro-bind", work, "/workspace"]
    if card:
        cmd += ["--bind", output, "/out"]
        # Independent runtime check before launching the submitted script.
        expected = str(uuid.UUID(card[1].removeprefix("GPU-")))
        guard = ("import torch,sys;sys.exit(0 if torch.cuda.device_count()==1 and "
                 f'str(torch.cuda.get_device_properties(0).uuid)=="{expected}" else 73)')
        script = "/opt/env/bin/python -I -c '" + guard + "' || exit 73\n" + script
    else:
        for part in ("src", "runs"):
            cmd += ["--bind", work / part, "/workspace/" + part]
    cmd += ["--chdir", "/workspace", "--", "/bin/bash", "--noprofile", "--norc", "-ec", script]
    ok = lambda: usage_ok(work, policy.DISK_GIB, output)
    # Leave CPU commands available for file cleanup.
    if card and not ok():
        raise ValueError("工作区已超额，请先清理")
    rc, out, elapsed, fault = bounded(cmd, seconds, monitor=ok)
    return dict(rc=rc, seconds=elapsed, output=out.decode("utf-8", "replace")[-14000:],
                error=fault)


def regular(work, name, max_bytes=MAX_MODEL):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("只接受工作区相对路径")
    p = work
    for part in path.parts:
        p = p / part
        if p.is_symlink():
            raise ValueError("请提供常规文件")
    st = p.stat()
    if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= max_bytes or st.st_nlink != 1:
        raise ValueError("文件为空、过大或不符合要求")
    return p


def validate(model, mode, indices=None):
    private = STORE / "assets/validation"
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        if mode == "course":
            images = private / "images.npy"
            y = np.load(private / "labels.npy", allow_pickle=False)
            keep = np.load(private / "unique.npy", allow_pickle=False)
        else:
            raise ValueError("未知模式")
        cmd = base() + ["--ro-bind", HERE / "infer.py", "/infer.py",
                        "--ro-bind", model, "/input/model.ts",
                        "--ro-bind", images, "/input/images.npy",
                        "--chdir", "/tmp", "--", "/opt/env/bin/python", "-I", "/infer.py"]
        rc, out, elapsed, fault = bounded(cmd, max(900, 30 + math.ceil(len(y)*.03)), True)
        if rc != 0 or fault or len(out) != 8 + len(y):
            raise ValueError("模型加载、输出契约或推理耗时检查失败。请在工作区使用 CPU 自检。")
        params, = struct.unpack("<Q", out[:8])
        pred = np.frombuffer(out[8:], dtype=np.uint8)
        if np.any(pred >= 100):
            raise ValueError("预测类别无效")
        correct = pred == y
        count = len(y)
        return dict(val=round(float(correct.mean()), 8) if count else None,
                    n=count, params=params, eval_s=elapsed,
                    audit_val=round(float(correct[keep].mean()), 8) if keep is not None else None)
