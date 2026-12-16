"""Temporary fixtures only. Never calls any model provider or the final test service."""
from pathlib import Path
import json
import os
import shlex
import sys
import tempfile
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import admin
import cage
import gate
import policy
import prepare
from paths import STORE, digest, read, save


def interact(path, s, req):
    offer = gate.reserve(path, s)
    answer = dict(reply=policy.pack(req), ticket=offer["ticket"])
    ack = gate.answer(path, s, answer)
    if ack["result"].get("error"):
        raise AssertionError(ack["result"]["error"])
    assert "error" in gate.answer(path, s, answer)
    return offer, ack


def candidate(n, use_skill=False):
    d = dict(action="submit", round=n, cmd="python src/train.py",
             change=f"try {n}", why="evidence", selection="lowest loss",
             split="default", seed=n, epochs=1)
    if use_skill:
        d["skill_use"] = "use prior errors"
    return d


def fixture(root, mode):
    name = "fixture-" + mode
    batch = root / "batches" / name
    batch.mkdir(parents=True)
    a = dict(val=0.616, sha256=digest(root / "assets/baseline/model.ts"))
    meta = dict(batch=name, mode=mode, baseline=a, order=["one","two"],
                pairs={"example":dict(B="one", C="two")}, limits=policy.LIMITS)
    runs = {}
    for arm, rid in meta["pairs"]["example"].items():
        s = admin.initial(name, "example", arm, mode, policy.LIMITS, a)
        p = root / "runs" / rid
        admin.provision(p, s)
        runs[arm] = (p, s)
    return meta, runs


def protocol(root, mode):
    meta, jobs = fixture(root, mode)
    try:
        admin.finalize(meta, lambda p, j: sys.exit("EARLY TEST"))
        raise AssertionError("early selection")
    except ValueError:
        pass
    b, c = jobs["B"][1], jobs["C"][1]
    assert policy.render(b) == policy.render(c)
    try:
        policy.check_action(c, dict(action="reflect", skill="x"*60))
        raise AssertionError("early intervention")
    except ValueError:
        pass
    def fake_command(run,s,req,event,output):
        assert read(event/"plan.json") == read(run/"state.json")["plan"]
        (output/"model.ts").write_bytes(bytes([req["round"]]))
        save(output/"val_ids.json", [0,1])
        save(output/"metrics.json",dict(internal_checks=20,selected_step=2000))
        return dict(rc=0, output="20 checks")
    with patch.object(cage, "validate") as validate, patch.object(gate,"command",fake_command):
        for n in range(1, 11):
            val = 0.6 + n/100 if n != 10 else 0.59
            validate.return_value = None
            validate.side_effect = lambda *args: dict(val=val, n=5000, params=123,
                                                    eval_s=2, audit_val=0.65)
            for arm, (run, s) in jobs.items():
                submit = candidate(n, arm=="C" and n>5)
                if n == 5:
                    with patch.object(cage,"validate",side_effect=ValueError("rejected candidate")):
                        failed = gate.reserve(run,s)
                        resp = gate.answer(run,s,dict(ticket=failed["ticket"],reply=policy.pack(submit)))
                    assert resp["rounds"]==4 and resp["phase"]=="work"
                    assert "instruction" not in resp["result"] and not (run/"work/runs/r5").exists()
                    assert read(run/"state.json")["plan"]["round"]==5
                    submit["repair"]="fix contract"
                    for change in (dict(seed=123), dict(change="switch"), dict(round=6)):
                        try:
                            policy.check_action(s,{**submit,**change})
                            raise AssertionError("changed proposal")
                        except ValueError:
                            pass
                offer, ack = interact(run, s, submit)
                assert ("instruction" in ack["result"]) == (arm == "C" and n == 5)
                assert "audit_val" not in policy.pack(ack)
                assert ack["last"]["reported_internal_checks"]==20 and ack["rounds"]==n
                assert ack["outer_scores"]==(n if mode=="course" else 0)
                assert ack["last"]["attempts"]==(2 if n==5 else 1)
                assert (run / f"work/runs/r{n}/model.ts").exists()
                try:
                    policy.check_action(s,submit)
                    raise AssertionError("old round accepted twice")
                except ValueError:
                    pass
                if n <= 5:
                    assert "Skill" not in offer["prompt"] and policy.INTERVENTION not in offer["prompt"]
                    if arm == "B":
                        prompt = offer["prompt"]
                    else:
                        assert prompt == offer["prompt"]
                elif arm == "C":
                    assert skill in offer["prompt"]
                if arm == "C" and n == 5:
                    assert policy.phase(read(run/"state.json")) == "reflect"
                    assert policy.INTERVENTION in policy.render(read(run/"state.json"))
                    try:
                        policy.check_action(s, {"action":"train","cmd":"true"})
                        raise AssertionError("bypassed revision")
                    except ValueError:
                        pass
                    skill = "review evidence from all five trials and use errors to choose each next step"
                    offer, _ = interact(run, s, dict(action="reflect",skill=skill))
                    assert policy.INTERVENTION in offer["prompt"]
                    assert read(run / "state.json")["skill"] == skill
                    try:
                        policy.check_action(s, dict(action="reflect",skill=skill))
                        raise AssertionError("second intervention")
                    except ValueError:
                        pass
    for run, s in jobs.values():
        assert s["chosen"] == 9
        assert gate.reserve(run,s)["done"]
    assert c["calls"] == b["calls"]+1
    called = []
    def test(path, job):
        called.append(job)
        return dict(score=.7, total=10000, correct=7000)
    with patch.object(admin, "external_test", side_effect=AssertionError):
        admin.finalize(meta,test)
        admin.finalize(meta,test)
    assert len(called)==2  # baseline plus a single unique candidate
    obj = admin.report(meta)
    assert len(obj["attempts"])==22 and sum(t["scored"] for t in obj["attempts"])==20
    assert sum(bool(t["repair"]) for t in obj["attempts"])==2
    assert len(obj["records"])==21 and obj["pairs"][0]["test_C_minus_B_pp"] == 0
    assert obj["skills"]["two"]["content"]==skill and "one" not in obj["skills"]
    assert ("extra_gain_pp" in obj["pairs"][0]) == (mode=="course")
    print("PASS", mode, "20 mocked scores, timely intervention, replay, lock, offline final and report")


def real_smoke(root):
    run = root / "sample"
    a = dict(sha256=digest(STORE / "assets/baseline/model.ts"), val=.616)
    s = admin.initial("sample","no-model","C","course",policy.LIMITS,a)
    admin.provision(run, s)
    cmd = """set -eu
test ! -e __RSI_ROOT__
test ! -e __RSI_SSH_DIR__
test ! -e /run/mlrsi_proxy
test ! -e /data/val.npz
test ! -e /workspace/.mlrsi
test ! -e /dev/nvidia0
test -z "${OPENAI_API_KEY:-}${SSH_AUTH_SOCK:-}${HTTP_PROXY:-}"
test "$HOME" = /tmp/home
test ! -e /data/train.npz
test -e /data/preview.npz
test ! -w /baseline/model.ts
python -c 'import socket;assert [n for i,n in socket.if_nameindex()]==["lo"]'
printf 'isolation ok'
"""
    cmd = cmd.replace("__RSI_ROOT__",shlex.quote(str(STORE.parent))).replace("__RSI_SSH_DIR__",shlex.quote(str(Path.home()/".ssh")))
    _, res = interact(run,s,dict(action="exec",cmd=cmd))
    assert res["result"]["rc"]==0, res
    try:
        policy.check_action(s,dict(action="train",cmd="true"))
        raise AssertionError("old training loophole")
    except ValueError:
        pass
    cmd = """test ! -w src/train.py
test -e /data/train.npz
test ! -e /data/val.npz
python -c 'import torch;assert torch.cuda.is_available() and torch.cuda.device_count()==1'
python -u src/train.py --epochs 13 --val-per-class 20 --eval-every 1000 --select loss
"""
    req = dict(candidate(1), seed=0, epochs=13, split="43k + 2k", cmd=cmd)
    _, r = interact(run,s,req)
    device = read(run/"events/002/device.json")
    assert device["minor"] == cage.device_minor(device["uuid"])
    print("PASS runtime CUDA UUID and minor",device)
    print("GPU:",r["result"]["output"][-800:])
    assert r["rounds"]==r["outer_scores"]==1 and r["last"]["params"]==1198916
    import csv
    outdir=run/"work/runs/r1"
    # Simulate a disconnect between the state commit and exposing the training artifacts.
    outdir.rename(run/"archives/002/pending_output")
    gate.publish_output(run,read(run/"state.json"))
    assert outdir.is_dir() and len(read(run/"state.json")["rounds"])==1
    with (outdir/"train_log.csv").open() as f:
        checks=list(csv.DictReader(f))
    assert [int(row["step"]) for row in checks]==[1000,2000,2184]
    assert r["last"]["reported_internal_checks"]==3 and r["last"]["n"]==5000
    best=min(checks,key=lambda row:float(row["val_loss"]))
    assert r["last"]["reported_selected_step"]==int(best["step"])
    assert digest(outdir/"model.ts")==r["last"]["sha256"]
    assert digest(run/"archives/002/model.ts")==r["last"]["sha256"]
    verify = """cd src
python - <<'END'
import torch
from model import SmallCNN,NormalizedExport
p="../runs/r1/"
ckpt=torch.load(p+"checkpoint.pt",map_location="cpu",weights_only=True)
base=SmallCNN()
base.load_state_dict(ckpt["state_dict"])
ref=NormalizedExport(base,ckpt["mean"],ckpt["std"]).eval()
ts=torch.jit.load(p+"model.ts",map_location="cpu").eval()
x=torch.rand(11,3,32,32)
torch.testing.assert_close(ts(x),ref(x))
print(ckpt["selected_step"])
END"""
    _, checked=interact(run,s,dict(action="exec",cmd=verify))
    assert checked["result"]["rc"]==0 and int(checked["result"]["output"].strip())==int(best["step"]),checked
    print("PASS 3 internal checks / 1 round / 1 outer score. Export matches selected checkpoint at",best["step"])
    print("PASS real GPU, 43k training, 2k internal, 5k outer",r["last"]["val"])


def main():
    os.umask(0o077)
    prepare.verify()
    assert policy.LIMITS=={"rounds":10}
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        s=admin.initial("check","test","B","course",policy.LIMITS,{"sha256":"x","val":.616})
        s.update(calls=150,compute_s=18000,failures=24)
        run=Path(tmp)
        (run/"events").mkdir()
        assert gate.reserve(run,s)["ticket"]==151
        policy.check_action(s,candidate(1))
        print("PASS no budget stops at 151 requests / 18000s / 24 failures")
    for mode in ("course",):
        with tempfile.TemporaryDirectory(dir=STORE) as tmp:
            root = Path(tmp)
            for sub in ("runs","reports"):
                (root / sub).mkdir()
            (root / "assets").symlink_to(STORE / "assets")
            with patch.object(admin,"STORE",root):
                protocol(root,mode)
    if "--gpu" in sys.argv:
        with tempfile.TemporaryDirectory(dir=STORE) as tmp:
            real_smoke(Path(tmp))
    print("PASS all requested tests")


if __name__ == "__main__":
    main()
