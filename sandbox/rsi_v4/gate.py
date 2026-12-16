"""SSH JSON-lines gateway. The local orchestrator holds the connection, never the LLM."""
from pathlib import Path
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cage
import policy
import prepare
from paths import (MIB, STORE, code_hash, digest, exclusive, put, read,
                   safe_id, save, stamp)


def snapshot(src, target):
    if not src.is_dir() or src.is_symlink():
        raise ValueError("src 必须是正常目录")
    target.mkdir()
    n = total = 0
    def fail(exc):
        raise exc
    for root, dirs, files in os.walk(src, onerror=fail):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
        n += len(files) + len(dirs)
        if n > 2000:
            raise ValueError("src 文件过多，请将训练输出放进 runs")
        if any((Path(root) / d).is_symlink() for d in dirs):
            raise ValueError("src 中不能使用符号链接")
        for name in files:
            p = Path(root) / name
            rel = p.relative_to(src)
            if p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1:
                raise ValueError("src 只接受普通文件")
            total += p.stat().st_size
            if total > 16 * MIB:
                raise ValueError("src 请控制在 16 MiB 内，大文件放在 runs 下")
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target / rel)
    if not any(p.is_file() for p in target.rglob("*")):
        raise ValueError("src 缺少复现代码")


def choose(s, number, reason):
    s["chosen"] = number
    s["reason"] = reason
    s["sealed"] = stamp()
    for r in s["rounds"]:
        r["final"] = r["round"] == number


def public(s):
    return dict(phase=policy.phase(s), calls=s["calls"], compute_s=s["compute_s"],
                rounds=len(s["rounds"]), failures=s["failures"], chosen=s["chosen"],
                outer_scores=sum(r["score_kind"]=="outer" for r in s["rounds"]),
                last=s["rounds"][-1] if s["rounds"] else None)


def training_summary(output, archive):
    """Optional self-reported metrics, never used for the official score or rank."""
    metrics = {}
    for item in ("train_log.csv", "metrics.json", "val_ids.json"):
        try:
            src = cage.regular(output, item, 2*MIB)
            shutil.copyfile(src, archive / item)
            if item == "metrics.json":
                data = read(src)
                if isinstance(data, dict):
                    for k in ("epochs", "internal_checks", "optimizer_steps",
                              "selected_step", "selected_epoch"):
                        value = data.get(k)
                        if type(value) is int and 0 <= value < 10**12:
                            metrics["reported_"+k] = value
        except (ValueError, OSError, RecursionError):
            continue
    return metrics


def submit(run, s, req, event):
    n = len(s["rounds"])+1
    final = run / "work/runs" / f"r{n}"
    if final.exists() or final.is_symlink():
        raise ValueError(f"请先把 runs/r{n} 移到其他目录，留给评分器写入")
    if not s.get("plan"):
        fields = ("round", "change", "why", "split", "selection", "epochs", "seed")
        s["plan"] = {k:req[k] for k in fields}
        if s["skill"]:
            s["plan"].update(skill_use=req["skill_use"], skill_sha256=s["skill_sha256"])
        s["plan_call"] = s["calls"]
        s["attempts"] = 0
    s["attempts"] += 1
    save(event / "attempt.json", dict(repair=req["repair"] if s["attempts"]>1 else ""))
    save(event / "plan.json", s["plan"])
    save(run / "state.json", s)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        archive, output = Path(tmp)/"submission", Path(tmp)/"out"
        archive.mkdir()
        output.mkdir()
        snapshot(run / "work/src", archive / "src")
        # Keep an audit trail even when the candidate fails before scoring.
        save(event / "sources.json", {str(p.relative_to(archive / "src")):digest(p)
             for p in sorted((archive / "src").rglob("*")) if p.is_file()})
        shutil.copyfile(event / "plan.json", archive / "plan.json")
        put(archive / "command.sh", req["cmd"].encode())
        result = command(run, s, req, event, output)
        save(event / "training.json", result)
        if result["rc"] != 0:
            # Do not return validation curves for an unscored training attempt.
            lines = result["output"].splitlines()
            errors = [line[:360] for line in lines
                      if re.match(r'^(?:[\w.]+(?:Error|Exception):| +File "|bash: |[\w./-]+: error:)', line)]
            detail = result["error"] or " ".join(errors[-3:]) or f"exit {result['rc']}"
            raise ValueError("训练失败，仅修复运行错误后重试。"+detail)
        if not cage.usage_ok(run/"work", policy.DISK_GIB, output):
            raise ValueError("输出超额。清理历史大文件后修复重试。")
        try:
            model = cage.regular(output, "model.ts")
        except OSError:
            raise ValueError("缺少本次生成的 /out/model.ts")
        sha = digest(model)
        if sha == s["base_sha"] or sha in [r["sha256"] for r in s["rounds"]]:
            raise ValueError("该模型文件已经评测过")
        ids = None
        shutil.copyfile(model, archive / "model.ts")
        if digest(archive / "model.ts") != sha:
            raise ValueError("归档校验失败")
        metrics = training_summary(output,archive)
        score = cage.validate(archive / "model.ts", s["mode"], ids)
        audit = score.pop("audit_val")
        if s["mode"] == "course" and (score["n"] != 5000 or score["val"] is None):
            raise ValueError("外层验证未完成")
        r = dict(s["plan"], **score, **metrics, model=f"runs/r{n}/model.ts",
                 score_kind="outer",
                 call=s["calls"], plan_call=s["plan_call"], attempts=s["attempts"],
                 plan_sha256=digest(archive/"plan.json"), sha256=sha,
                 compute_s=round(s["compute_s"]-s["last_compute_s"],3),
                 gpu_s=round(s["gpu_s"]-s["last_gpu_s"],3))
        if s["mode"]=="course":
            r["new_best"] = r["val"] > s["best_val"]
        save(archive / "receipt.json", dict(r, audit_val=audit, timestamp=stamp()))
        output.rename(archive / "pending_output")
        archive.rename(run / "archives" / f"{s['calls']:03}")
    s["rounds"].append(r)
    s.update(last_compute_s=s["compute_s"], last_gpu_s=s["gpu_s"], plan=None)
    if r.get("new_best"):
        s.update(best_val=r["val"], best_round=n)
    if n == s["limits"]["rounds"] and s["mode"] == "course":
        choose(s, s["best_round"], "外层验证集 top-1 最高，同分取最早轮次，包含第 0 轮")
    # Commit the round before making any training logs visible in the workspace.
    # On reconnect, publish only the output of an already-committed score.
    save(run / "state.json", s)
    publish_output(run, s)
    response = dict(scored=r, output=result["output"])
    if policy.phase(s) == "reflect":
        response["instruction"] = policy.INTERVENTION
    return response


def publish_output(run, s):
    if not s["rounds"]:
        return
    r = s["rounds"][-1]
    pending = run / "archives" / f"{r['call']:03}" / "pending_output"
    if pending.is_dir():
        pending.rename(run / "work/runs" / f"r{r['round']}")


def command(run, s, req, event, output=None):
    use_gpu = output is not None
    with contextlib.ExitStack() as stack:
        card = None
        if use_gpu:
            save(event / "activity.json", dict(stage="gpu_queue",at=stamp()))
            card = stack.enter_context(cage.queued_gpu())
            save(event / "device.json", dict(index=card[0], uuid=card[1],
                 minor=cage.device_minor(card[1]), memory_mib=card[2], utilization_pct=card[3]))
        save(event / "activity.json", dict(stage="training" if card else "cpu",at=stamp()))
        result = cage.execute(run, s, req["cmd"], card, None, output)
        s["compute_s"] = round(s["compute_s"] + result["seconds"], 3)
        if card:
            s["gpu_s"] = round(s["gpu_s"] + result["seconds"], 3)
        save(run / "state.json", s)
        save(event / "activity.json", dict(stage="validating" if card and result["rc"]==0 else "returned",at=stamp()))
        return result


def apply(run, s, req, event):
    action = policy.check_action(s, req)
    if action == "reflect":
        skill = req["skill"].strip()
        put(run / "SKILL.md", skill.encode())
        s.update(skill=skill, skill_call=s["calls"],
                 skill_sha256=hashlib.sha256(skill.encode()).hexdigest())
        return dict(saved=True, use_in_rounds=[6, 7, 8, 9, 10])
    if action == "submit":
        try:
            return submit(run, s, req, event)
        except BlockingIOError as exc:
            raise ValueError(str(exc)) from None
        except (OSError, ValueError, RecursionError):
            if len(s["rounds"]) < req["round"]:
                s["failures"] += 1
            raise
    return command(run, s, req, event)


def unpack_reply(reply):
    if type(reply) is not str or len(reply) > 80000:
        raise ValueError("回复长度无效")
    txt = reply.strip()
    if txt.startswith("```") and txt.endswith("```"):
        txt = txt.split("\n", 1)[-1][:-3].strip()
    data = json.loads(txt)
    # Validate Unicode and nonfinite numbers before applying any action.
    policy.pack(data).encode("utf-8")
    return data


def reserve(run, s):
    if policy.phase(s) == "closed":
        return {"done": True, **public(s)}
    ticket = s["calls"] + 1
    s.update(calls=ticket, pending=ticket)
    prompt = policy.render(s)
    event = run / "events" / f"{ticket:03}"
    event.mkdir(exist_ok=True)
    put(event / "prompt.txt", prompt.encode())
    save(event / "start.json", dict(start=stamp(), phase=policy.phase(s),
         sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    save(run / "state.json", s)
    return dict(ticket=ticket, prompt=prompt, max_tokens=None)


def answer(run, s, msg):
    ticket = msg.get("ticket")
    if type(ticket) is not int or ticket != s.get("pending"):
        return {"error": "无效或已处理的调用编号", **public(s)}
    event = run / "events" / f"{ticket:03}"
    reply = msg.get("reply", "")
    if type(reply) is not str or len(reply) > 80000:
        reply = ""
    reply = reply.encode("utf-8", "replace").decode("utf-8")
    usage = {k: v for k, v in msg.get("usage", {}).items()
             if k in ("input_tokens", "output_tokens", "total_tokens", "latency_ms")
             and type(v) is int and 0 <= v <= 10**10} if isinstance(msg.get("usage"), dict) else {}
    save(event / "reply.json", dict(reply=reply, received=stamp(), usage=usage))
    s["pending"] = None
    save(run / "state.json", s)
    try:
        req = unpack_reply(reply)
        result = apply(run, s, req, event)
    except (json.JSONDecodeError, UnicodeError, RecursionError):
        result = {"error": "需要有效的 UTF-8 JSON"}
    except (OSError, KeyError):
        result = {"error": "请检查文件路径、权限和格式，使用工作区内普通文件"}
    except ValueError as e:
        result = {"error": str(e)[:500]}
    save(event / "result.json", dict(result=result, finished=stamp()))
    # Keep the intervention once in the pending prompt and the frozen method thereafter.
    feedback = {k: v for k, v in result.items() if k != "instruction"}
    short = dict(reply=reply[-2500:], feedback=feedback)
    s["recent"] = s["recent"][-3:] + [short]
    for rec in s["recent"][:-1]:
        if "output" in rec["feedback"]:
            rec["feedback"]["output"] = rec["feedback"]["output"][-1200:]
    save(run / "state.json", s)
    return dict(result=result, **public(s))


def bind_client(root, s, req):
    """Keep local adapter and controller build fixed in each B/C pair."""
    adapter = req.get("adapter")
    if adapter not in ("chat", "responses", "gemini", "manual", "desktop", "codex-max", "neon-xhigh"):
        raise ValueError("unknown local adapter")
    version = req.get("client_sha256", "")
    if len(version) != 64 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("missing client version")
    key = hashlib.sha256(s["model"].encode()).hexdigest()[:16]
    path = root / f"client-{key}.json"
    contract = dict(model=s["model"], adapter=adapter, client_sha256=version)
    with exclusive(path.with_suffix(".lock")):
        if path.exists() and read(path) != contract:
            raise ValueError("同一模型的两组必须沿用相同接口和本机控制器版本")
        if not path.exists():
            save(path, contract)


def serve(run_id, batch):
    os.umask(0o077)
    run = STORE / "runs" / safe_id(run_id)
    meta = read(STORE / "batches" / safe_id(batch) / "batch.json")
    if run_id not in meta["order"] or code_hash() != meta["code_sha256"]:
        raise SystemExit("run or code version mismatch")
    if digest(STORE / "assets/manifest.json") != meta["assets_sha256"]:
        raise SystemExit("asset version mismatch")
    prepare.verify()
    with exclusive(run / "session.lock"):
        s = read(run / "state.json")
        if s["batch"] != batch or s["limits"] != meta["limits"]:
            raise SystemExit("configuration mismatch")
        publish_output(run,s)
        print(policy.pack(dict(model=s["model"], **public(s))), flush=True)
        while line := sys.stdin.buffer.readline(512000):
            if not line.endswith(b"\n"):
                return
            req = json.loads(line)
            if req.get("op") == "next":
                bind_client(STORE / "batches" / batch, s, req)
                # A disconnected desktop may already have a reply for its outstanding ticket.
                if s.get("pending") and req["adapter"] in ("desktop", "neon-xhigh"):
                    ticket = s["pending"]
                    event = run / "events" / f"{ticket:03}"
                    raw = (event / "prompt.txt").read_bytes()
                    if (event / "reply.json").exists() or hashlib.sha256(raw).hexdigest() != read(event/"start.json")["sha256"]:
                        raise RuntimeError("inconsistent outstanding request")
                    res = dict(ticket=ticket, prompt=raw.decode(), max_tokens=None)
                else:
                    res = reserve(run, s)
            elif req.get("op") == "answer":
                res = answer(run, s, req)
            else:
                res = public(s)
            print(policy.pack(res), flush=True)


if __name__ == "__main__":
    serve(sys.argv[2], sys.argv[1])
