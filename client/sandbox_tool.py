"""Standalone local participant tool. It only reads and publishes messages in this folder."""
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent


def status():
    try:
        return json.loads((HERE / "current.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"phase": "waiting"}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    obj = status()
    ticket = obj.get("ticket")
    msg = HERE / f"reply-{ticket}.json"
    if sys.argv[1:]==["send"]:
        if ticket is None or msg.exists():
            raise SystemExit("当前没有待回复的任务，运行 python sandbox.py 查询进度。")
        reply = (HERE / "action.json").read_text(encoding="utf-8-sig")
        if len(reply)>80000 or not isinstance(json.loads(reply),dict):
            raise SystemExit("action.json 应为一个 JSON 对象")
        tmp = HERE / f"draft-{ticket}.tmp"
        tmp.write_text(reply,encoding="utf-8")
        os.replace(tmp,msg)
        print(f"已提交动作 {ticket}，不要重复提交。",flush=True)
    deadline = time.monotonic() + 12
    while (obj.get("phase")=="waiting" or
           (ticket is not None and obj.get("ticket")==ticket and msg.exists())):
        if time.monotonic()>deadline:
            print("正在等待远端处理。稍后运行 python sandbox.py 取回结果。")
            return
        time.sleep(.3)
        obj = status()
    if "prompt" in obj:
        print(obj["prompt"])
    else:
        print(obj["phase"])


if __name__=="__main__":
    main()
