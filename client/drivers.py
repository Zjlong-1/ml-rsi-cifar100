"""Local participants. No provider secrets or SSH access in the participant folders."""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PROFILES = {"codex-max": "gpt-6.3-astra", "neon-xhigh": "gemini-4-neon"}


def write(path, text):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(text.encode("utf-8"))
    os.replace(f.name, path)


class Native:
    def __init__(self, kind, model, rid):
        if PROFILES[kind] != model:
            raise ValueError("模型与客户端不匹配")
        self.kind, self.model, self.rid = kind, model, rid
        self.logs = BASE / "monitor" / rid
        self.logs.mkdir(parents=True, exist_ok=True)
        self.cwd = BASE / "agent_sessions" / rid
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.exe = shutil.which("codex.exe") if kind=="codex-max" else None
        if kind=="codex-max" and not self.exe:
            raise RuntimeError("本机 Codex 不可用")
        print("本机通道",kind,self.cwd,flush=True)

    def log(self,**info):
        line = dict(at=time.strftime("%Y-%m-%dT%H:%M:%S"), **info)
        with (self.logs/"events.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(line,ensure_ascii=False)+"\n")

    def respond(self, offer):
        self.ticket = offer["ticket"]
        self.log(ticket=self.ticket,stage="model",profile=self.kind)
        prompt = offer["prompt"]
        if self.exe:
            raw,usage = self.codex(prompt)
        else:
            raw,usage = self.desktop(prompt),{}
        try:
            obj=json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
        except ValueError:
            obj={}
        self.log(ticket=self.ticket,stage="sent",action=obj.get("action") if isinstance(obj,dict) else None,usage=usage)
        if not self.exe:
            write(self.cwd/"CURRENT.md",f"等待服务器处理编号 {self.ticket}。收到下一任务前请勿重复发送。")
        return raw,usage

    def codex(self, prompt):
        args=[self.exe,"exec","--model",self.model,"-c",'model_reasoning_effort="max"',
              "--disable","shell_tool","--disable","apps","-c",'web_search="disabled"',
              "-c","memories.use_memories=false","--ignore-user-config","--ephemeral",
              "--skip-git-repo-check","--sandbox","read-only","--json","-"]
        p=subprocess.run(args,input=prompt.encode("utf-8"),cwd=self.cwd,capture_output=True,
                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        final=None
        used={}
        for row in p.stdout.decode("utf-8","replace").splitlines():
            try:
                event=json.loads(row)
            except ValueError:
                continue
            item=event.get("item",{})
            if event.get("type")=="item.completed" and item.get("type")=="agent_message":
                final=item.get("text")
            if event.get("type")=="turn.completed":
                u=event.get("usage",{})
                used={k:u[k] for k in ("input_tokens","output_tokens") if k in u}
                used["total_tokens"]=sum(used.values())
        if p.returncode or not final:
            self.log(stage="codex_error",code=p.returncode)
            raise RuntimeError("本机 Codex 未生成可用动作，请检查登录状态或用量")
        return final,used

    def desktop(self,prompt):
        destination=self.cwd/f"reply-{self.ticket}.json"
        write(self.cwd/"CURRENT.md",
              f"当前任务 {self.ticket}。请仅将一个 JSON 动作写入本目录 reply-{self.ticket}.json。\n\n"+prompt)
        while True:
            if destination.exists():
                if (destination.is_symlink() or not destination.is_file() or
                        destination.stat().st_nlink!=1 or destination.stat().st_size>360000):
                    raise ValueError("动作文件不符合协议")
                try:
                    raw=destination.read_text(encoding="utf-8-sig")
                    if isinstance(json.loads(raw),dict):
                        return raw
                except (ValueError,PermissionError):
                    pass
            time.sleep(.5)

    def record(self,info):
        self.log(ticket=self.ticket,stage=info["phase"],rounds=info["rounds"],
                 seconds=info["compute_s"],failures=info["failures"],
                 val=(info.get("last") or {}).get("val"),error=info["result"].get("error","")[:300])
        if info["phase"]=="closed" and not self.exe:
            write(self.cwd/"CURRENT.md","closed，实验已完成。请结束工作。")
