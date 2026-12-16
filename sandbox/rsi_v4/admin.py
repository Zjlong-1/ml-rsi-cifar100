"""Organizer only. Create balanced pairs, report, or evaluate a complete frozen batch."""
from pathlib import Path
import argparse
import shlex
import csv
import hashlib
import io
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cage
import policy
import prepare
from paths import (STORE, VENV, code_hash, digest, exclusive, put, read, safe_id,
                   save, stamp)

DEFAULT_MODELS = ["gpt-6.3-astra"]


def initial(batch, model, arm, mode, cfg, a):
    return dict(batch=batch, model=model, arm=arm, mode=mode, limits=cfg,
                base_sha=a["sha256"], best_val=a["val"], best_round=0,
                calls=0, pending=None, failures=0, plan=None,
                compute_s=0, last_compute_s=0, gpu_s=0, last_gpu_s=0,
                rounds=[], skill="", recent=[], chosen=None)


def provision(run, s):
    run.mkdir()
    for sub in ("events", "archives", "work", "work/runs"):
        (run / sub).mkdir()
    shutil.copytree(STORE / "assets/src", run / "work/src")
    save(run / "state.json", s)


def create(name, mode, models):
    if mode != "course":
        raise ValueError("仅允许课程实验")
    path = STORE / "batches" / safe_id(name)
    if path.exists() or not models or len(models) != len(set(models)):
        raise ValueError("批次已存在或模型清单无效")
    prepare.verify()
    baseline = STORE / "assets/baseline/model.ts"
    a = cage.validate(baseline, "course")
    if a["val"] != 0.616 or a["params"] != 1198916:
        raise ValueError("基线复核不通过，暂停开批")
    a.update(sha256=digest(baseline), round=0, epochs=40, seed=0,
             train_s=58.64, training_log_val=0.6166)
    cfg = policy.LIMITS.copy()
    pairs = {}
    models = list(models)
    secrets.SystemRandom().shuffle(models)
    first = secrets.randbelow(2)
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        root = Path(tmp)
        batch = root / "batch"
        batch.mkdir()
        for i, model in enumerate(models):
            if not model or len(model) > 120 or not model.isprintable():
                raise ValueError("模型名无效")
            ids = {}
            for arm in ("BC", "CB")[(i+first) % 2]:
                rid = secrets.token_hex(8)
                s = initial(name, model, arm, mode, cfg, a)
                provision(root / rid, s)
                ids[arm] = rid
            pairs[model] = ids
        order = [list(p.values())[i] for i in (0, 1) for p in pairs.values()]
        first_request = dict(read(root / order[0] / "state.json"), calls=1)
        data = dict(batch=name, mode=mode, pairs=pairs, order=order, created=stamp(), protocol=4,
                    baseline=a, assets_sha256=digest(STORE / "assets/manifest.json"),
                    code_sha256=code_hash(), limits=cfg,
                    initial_prompt_sha256=hashlib.sha256(
                        policy.render(first_request).encode()).hexdigest())
        save(batch / "batch.json", data)
        put(batch / "base.txt", (policy.BASE + "\n\n" + policy.MODES[mode]).encode())
        put(batch / "intervention.txt", policy.INTERVENTION.encode())
        libs = subprocess.check_output([VENV / "bin/python", "-I", "-B", "-c",
            'import importlib.metadata as m,sys;print(sys.version);print("\\n".join(sorted('
            'str(d.metadata["Name"])+"=="+d.version for d in m.distributions())))'])
        put(batch / "environment.txt", libs)
        for rid in order:
            (root / rid).rename(STORE / "runs" / rid)
        batch.rename(path)
    return data


def runs(meta):
    return {rid: read(STORE / "runs" / rid / "state.json") for rid in meta["order"]}


def archive(rid, r):
    return STORE / "runs" / rid / "archives" / f"{r['call']:03}"


def selection(meta, states):
    """Check every participant before any model is sent to the existing final evaluator."""
    a = meta["baseline"]
    a = dict(a, round=0)
    selected = {"A": (STORE / "assets/baseline/model.ts", a["sha256"])}
    for rid in meta["order"]:
        s = states[rid]
        if (len(s["rounds"]) != meta["limits"]["rounds"] or s["chosen"] is None or
                s["mode"] != meta["mode"] or s["limits"] != meta["limits"] or
                s["batch"] != meta["batch"] or meta["pairs"][s["model"]][s["arm"]] != rid):
            raise ValueError("整批尚未完成或设置不一致，不允许调用测试集")
        if s.get("plan") or [r["round"] for r in s["rounds"]] != list(range(1,11)):
            raise ValueError("轮次不连续或有未完成候选")
        for r in s["rounds"]:
            receipt = read(archive(rid,r) / "receipt.json")
            plan = read(archive(rid,r) / "plan.json")
            first = read(STORE / "runs" / rid / "events" / f"{r['plan_call']:03}" / "plan.json")
            if (first != plan or receipt["sha256"] != r["sha256"] or receipt["val"] != r["val"]
                    or any(plan[k] != r[k] for k in plan)
                    or digest(archive(rid,r) / "plan.json") != r["plan_sha256"]):
                raise ValueError("提交前的方案与评分收据不一致")
        if s["mode"] == "course":
            best = max([a, *s["rounds"]], key=lambda r:r["val"])
            if s["chosen"] != best["round"]:
                raise ValueError("最终选择未遵循预先约定的最高分规则")
        if s["arm"] == "C":
            if (not s["skill"] or not s["rounds"][4]["call"] < s["skill_call"] < s["rounds"][5]["call"]
                    or digest(STORE / "runs" / rid / "SKILL.md") != s["skill_sha256"]
                    or any(r.get("skill_sha256") != s["skill_sha256"] for r in s["rounds"][5:])):
                raise ValueError("缺少有效的策略修订或复用记录")
        if s["chosen"] == 0:
            selected[rid] = selected["A"]
        else:
            r = s["rounds"][s["chosen"]-1]
            selected[rid] = (archive(rid, r) / "model.ts", r["sha256"])
    for path, sha in selected.values():
        if digest(path) != sha:
            raise ValueError("归档模型校验失败")
    return selected


def external_test(path, job):
    """Use the existing A100 contract only after selection. No test media in this project."""
    root = os.environ["RSI_EVAL_ROOT"].rstrip("/")
    if not root.startswith("/"):
        raise ValueError("RSI_EVAL_ROOT must be an absolute path on the evaluation host")
    remote = shlex.join([root+"/venv/bin/python",root+"/run_eval.py","--job-id"])+" "
    with open(path, "rb") as model:
        p = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
                            "rsi-eval", remote + safe_id(job)], stdin=model,
                           capture_output=True, timeout=410)
    if p.returncode:
        raise RuntimeError("最终评测服务不可用或模型推理失败")
    result = json.loads(p.stdout.decode().strip().splitlines()[-1])
    c = result.get("correct")
    if (result.get("ok") is not True or result.get("total") != 10000
            or type(c) is not int or not 0 <= c <= 10000
            or not abs(c/10000 - float(result["score"])) <= 1e-6):
        raise RuntimeError("最终评测结果格式不符合契约")
    return dict(score=c/10000, correct=c, total=10000,
                inference_s=result.get("inference_seconds"), timestamp=stamp())


def finalize(meta, runner=external_test):
    root = STORE / "batches" / meta["batch"]
    with exclusive(root / "final.lock"):
        states = runs(meta)
        selected = selection(meta, states)
        plan = {k: dict(sha256=v[1], round=states[k]["chosen"] if k != "A" else 0)
                for k, v in selected.items()}
        frozen = root / "selection.json"
        if frozen.exists() and read(frozen) != plan:
            raise ValueError("已锁定的选择不允许改变")
        save(frozen, plan)
        results = root / "test_results.json"
        scores = read(results) if results.exists() else {}
        for key, (path, sha) in selected.items():
            if key in scores:
                if scores[key]["sha256"] != sha:
                    raise ValueError("测试归档校验失败")
                continue
            same = next((v for v in scores.values() if v["sha256"] == sha), None)
            if same is not None:
                scores[key] = same
            else:
                job = "rsi-" + hashlib.sha256((meta["batch"] + sha).encode()).hexdigest()[:20]
                scores[key] = dict(runner(path, job), sha256=sha)
            save(results, scores)
        return scores


def emit_csv(rows):
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "'" + v if type(v) is str and v.lstrip().startswith(
            ("=", "+", "-", "@", "\t", "\r")) else v for k, v in row.items()})
    return stream.getvalue().encode("utf-8-sig")


def report(meta):
    root = STORE / "batches" / meta["batch"]
    dest = STORE / "reports" / meta["batch"]
    dest.mkdir(exist_ok=True)
    states = runs(meta)
    file = root / "test_results.json"
    scores = read(file) if file.exists() else {}
    if len(scores) != len(states) + 1:
        scores = {}  # no partial leaderboard
    a = meta["baseline"]
    records = [dict(model_id="SmallCNN", model="baseline/model.ts", arm="A", **a)]
    skills = {}
    totals = []
    attempts = []
    for rid, s in states.items():
        events = STORE / "runs" / rid / "events"
        if s["skill"]:
            skills[rid] = dict(model=s["model"], content=s["skill"], call=s["skill_call"],
                               sha256=s["skill_sha256"])
        for p in sorted(events.glob("*/plan.json")):
            event = p.parent
            action = read(event / "attempt.json")
            outcome = read(event / "result.json")["result"] if (event/"result.json").exists() else {}
            attempts.append(dict(model_id=s["model"], arm=s["arm"], run=rid,
                                 call=int(event.name), round=read(p)["round"],
                                 repair=action.get("repair",""), plan_sha256=digest(p),
                                 sources_sha256=digest(event/"sources.json") if (event/"sources.json").exists() else None,
                                 scored=any(r["call"]==int(event.name) for r in s["rounds"]),
                                 error=outcome.get("error","")))
        usage = [read(p)["usage"] for p in events.glob("*/reply.json")]
        for r in s["rounds"]:
            info = read(archive(rid, r) / "receipt.json")
            records.append(dict(model_id=s["model"], arm=s["arm"], run=rid,
                                **info, selected=r["round"] == s["chosen"]))
        stat = dict(model=s["model"], arm=s["arm"], run=rid, rounds=len(s["rounds"]),
                    chosen=s["chosen"], requests=s["calls"], compute_s=s["compute_s"],
                    gpu_s=s["gpu_s"], failed_attempts=s["failures"],
                    outer_scores=sum(r["score_kind"]=="outer" for r in s["rounds"]),
                    pending_round=(s.get("plan") or {}).get("round"),
                    skill_call=s.get("skill_call"), tokens_reported_calls=sum(
                        "total_tokens" in u for u in usage), ai_measured_calls=sum(
                        "latency_ms" in u for u in usage),
                    ai_s=sum(u.get("latency_ms", 0) for u in usage)/1000,
                    total_tokens=sum(u.get("total_tokens", 0) for u in usage))
        adapter = root / ("client-" + hashlib.sha256(s["model"].encode()).hexdigest()[:16] + ".json")
        stat["adapter"] = read(adapter)["adapter"] if adapter.exists() else None
        if not stat["tokens_reported_calls"]:
            stat["total_tokens"] = None
        if not stat["ai_measured_calls"]:
            stat["ai_s"] = None
        if s["mode"] == "course":
            for n in (5, 10):
                if len(s["rounds"]) >= n:
                    stat[f"best{n}"] = max([a["val"]] + [r["val"] for r in s["rounds"][:n]])
            if "best10" in stat:
                stat["post_gain_pp"] = round(100*(stat["best10"]-stat["best5"]), 5)
                stat["gain_vs_A_pp"] = round(100*(stat["best10"]-a["val"]), 5)
        if scores:
            stat["test"] = scores[rid]["score"]
            stat["test_gain_vs_A_pp"] = round(100*(stat["test"]-scores["A"]["score"]), 5)
        totals.append(stat)
    paired = []
    for model in meta["pairs"]:
        b, c = [next(r for r in totals if r["model"] == model and r["arm"] == arm)
                for arm in "BC"]
        p = dict(model=model, B_rounds=b["rounds"], C_rounds=c["rounds"],
                 B_calls=b["requests"], C_calls=c["requests"],
                 B_gpu_s=b["gpu_s"], C_gpu_s=c["gpu_s"])
        if "best10" in b and "best10" in c:
            p.update(B_gain_pp=b["post_gain_pp"], C_gain_pp=c["post_gain_pp"],
                     extra_gain_pp=round(c["post_gain_pp"] - b["post_gain_pp"], 5),
                     start_gap_pp=round(100*(c["best5"]-b["best5"]), 5))
        if scores:
            p.update(test_C_minus_B_pp=round(100*(c["test"]-b["test"]), 5))
        paired.append(p)
    for filename, rows in [("rounds", records), ("runs", totals), ("pairs", paired), ("attempts", attempts)]:
        put(dest / (filename+".csv"), emit_csv(rows))
    obj = dict(batch=meta["batch"], mode=meta["mode"], baseline=a, runs=totals,
               pairs=paired, records=records, attempts=attempts, tests=scores, skills=skills,
               limits=meta["limits"], code_sha256=meta.get("code_sha256"))
    save(dest / "summary.json", obj)
    return obj


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["create", "report", "status", "finalize"])
    parser.add_argument("batch", type=safe_id)
    parser.add_argument("--mode", choices=policy.MODES, default="course")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()
    if args.op == "create":
        meta = create(args.batch, args.mode, args.models)
    else:
        meta = read(STORE / "batches" / args.batch / "batch.json")
    if args.op == "finalize":
        finalize(meta)
    if args.op in ("report", "finalize"):
        print(policy.pack(report(meta)))
    else:
        # The local dispatcher needs model and run ID only.
        print(policy.pack(dict(batch=meta["batch"], mode=meta["mode"],
              order=[dict(id=k, model=s["model"], calls=s["calls"],
                          rounds=len(s["rounds"]), locked=s["chosen"] is not None)
                     for k, s in runs(meta).items()])))


if __name__ == "__main__":
    main()
