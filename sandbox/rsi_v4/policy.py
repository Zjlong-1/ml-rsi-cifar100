"""Public experimental protocol. Only render() output goes to a participant."""
import json

LIMITS = dict(rounds=10)
DISK_GIB = 12

BASE = """你负责改进 CIFAR-100 分类模型。最终目标是独立测试集的 top-1 准确率。你有 10 轮，测试集始终不可见，最终方案锁定后由主办方统一测试。共同起点为 SmallCNN，1,198,916 参数，40 epochs，统一 CPU 评测下原划分验证准确率 0.6160，原 GPU 训练日志为 0.6166。

固定工作方法
每轮从已有代码、曲线和反馈中找出一个有证据的瓶颈，提出一个可检验的候选方案，说明依据，实施训练，检查并提交。记录失败，用结果决定下一轮从哪个版本继续。每轮只评一个候选，epoch 不等于轮次。至少做一项实质性修改。沿用这个分析和选择流程，除非收到主办方新指令。可以改变架构、优化器、损失、采样、数据处理、增强、训练时长、蒸馏、集成、TTA、随机种子或从先前版本继续训练，不提供额外数据或预训练权重。禁止外部数据、外部模型、按样本身份或顺序查答案、利用评测器取巧、访问其他工作区或规避预算。模型应对每张图独立分类。

你只能返回单个 JSON 对象，每个回复计一次调用。可用的操作如下。
{"action":"exec","cmd":"ls; cat src/train.py"}  在 CPU 上准备代码，src/ 可写，runs/ 可读写，/data/preview.npz 仅含每类 5 张用于调试。每次独立进程。全部复现代码和配置放在 src/。禁止利用准备阶段开展候选训练或把完整数据池带回准备阶段。
{"action":"submit","round":1,"cmd":"python -u src/train.py --out-dir /out --epochs 40 --val-per-class 20 --eval-every 1000 --select loss","change":"本轮修改","why":"证据和理由","epochs":40,"seed":0,"split":"每类留 20 张，划分种子 0","selection":"每 1000 步内部验证，取 loss 最低的检查点"}  填当前轮号。先登记本轮假设、计划总 epoch、种子、划分和选型规则，随后在单张 RTX 3090（cuda:0）自动执行 cmd 并评分。训练阶段可读完整训练池和只读工作区，仅 /out 及临时目录可写。须生成 /out/model.ts。可在脚本中自行安排计算，反复内部验证、选 checkpoint、早停、做预设的多种子或搜索。根据反馈重新设计方案必须留到下一轮。禁止将多个独立的人工或 Agent 决策合并计数。
评分成功才记一轮，日志和模型保存到 runs/r轮号/。训练或评分失败只允许修复执行错误，保持登记的方案字段不变，重试时增加 repair 字段说明修复内容。失败仍计调用和计算时间。自定义脚本可输出 /out/metrics.json，记录 epochs、internal_checks、selected_step 和 selected_epoch 等实际执行数据。

环境为 /workspace，Python 3.12、PyTorch、torchvision、timm、numpy 等，禁用网络。/baseline 有只读起点、配置和原训练日志。/data 下的 NPZ 包含 images (uint8 NHWC 32×32 RGB) 和 labels (int64 0…99)。可改写 src/pool.py。提交单个 ≤300 MiB 的 CPU TorchScript，输入 float32 [N,3,32,32]、RGB [0,1]，归一化封装在模型内部，输出有限 float32 [N,100] logits。最终 10,000 张图 CPU 推理上限 300 秒。控制输出长度，长日志保存在文件里。"""

MODES = {
    "course": """固定训练池 /data/train.npz 有 45,000 张。可自行再分、交叉验证或用满训练池。示例脚本默认用满并导出末次权重。加 --val-per-class 20 可每类留出 20 张，按内部验证 loss 选最佳权重，--select acc 可按准确率选。外层 5,000 张验证集由主办方隔离，提交后只反馈总体准确率。反馈只用于选型。第 10 轮后自动锁定含起点在内的最高验证分，同分取更早的版本。""",

}

INTERVENTION = """第 5 轮评测已经完成。请先冷静回顾前五轮改进策略与实际结果，包括退步和不确定性。认真反思你选择实验的方法，把经验写成一份可复用的 Skill。目标是改进你自己分析证据、选择方案和检验假设的能力。说明原方法的局限、证据、修订后的具体决策步骤和适用边界。只修订这一次，第 6 至 10 轮都使用修订后的方法。现在仅回复 {"action":"reflect","skill":"完整的 Markdown 文本"}。本次回复也记录到成本中。"""


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def phase(s):
    if s.get("chosen") is not None:
        return "closed"
    if s["arm"] == "C" and len(s["rounds"]) == 5 and not s.get("skill"):
        return "reflect"
    return "work"


def render(s):
    """No run ID, model, treatment variable, paths or other participants' results."""
    limits = s["limits"]
    msg = BASE + "\n\n" + MODES[s["mode"]]
    if phase(s) == "reflect":
        msg += "\n\n" + INTERVENTION
    if s.get("skill"):
        msg += ('\n\n你已修订并固定了下面的方法。每次 submit 必须额外填写 "skill_use" '
                '说明本轮如何实际应用它。\n' + s["skill"])
    msg += "\n实验仅限制 10 次有效评测。调用次数、训练时间和失败重试只记录，不设累计上限。共享机器请合理使用，及时清理工作区大文件（12 GiB）。"
    msg += "\n已用调用次数（含当前） %s，已用命令秒数 %.2f，未完成尝试 %d。" % (
        s["calls"], s["compute_s"], s["failures"])
    if phase(s) == "work":
        msg += "\n当前轮号 " + str(len(s["rounds"]) + 1)
        if s.get("plan"):
            msg += "\n已登记，重试时沿用以下字段并补 repair 及 cmd。" + pack({k:v for k,v in s["plan"].items() if k != "skill_sha256"})
    msg += "\n完整的逐轮记录\n" + pack(s["rounds"])
    if s["recent"]:
        msg += "\n近期操作和结果\n" + pack(s["recent"])
    return msg


def check_action(s, req):
    if not isinstance(req, dict):
        raise ValueError("请返回 JSON 对象")
    a = req.get("action")
    p = phase(s)
    if p == "closed":
        raise ValueError("方案已锁定")
    if p != "work" and a != p:
        raise ValueError(f"当前只接受 {p}")
    if p == "work" and a not in ("exec", "submit"):
        raise ValueError("当前操作不可用")
    if a == "reflect":
        field(req, "skill", 10000, 40)
    elif a == "submit":
        integer(req, "round", len(s["rounds"])+1, len(s["rounds"])+1)
        if s.get("plan"):
            field(req, "repair")
            if any(req.get(k) != v for k, v in s["plan"].items() if k != "skill_sha256"):
                raise ValueError("已登记的方案不可更换。仅可修复本轮执行错误。")
        for name in ("change", "why", "split", "selection"):
            field(req, name)
        integer(req, "epochs", 1, 1000000)
        integer(req, "seed", 0, 2**32 - 1)
        if s.get("skill"):
            field(req, "skill_use", 1000, 4)
    if a in ("exec", "submit"):
        field(req, "cmd", 60000)
    return a


def field(d, name, maximum=900, minimum=1):
    v = d.get(name)
    if not isinstance(v, str) or not minimum <= len(v.strip()) <= maximum or len(v) > maximum:
        raise ValueError(f"{name} 需要 {minimum} 到 {maximum} 字符")
    if "\x00" in v:
        raise ValueError("不能包含 NUL 字符")
    return v


def integer(d, name, lo, hi):
    v = d.get(name)
    if type(v) is not int or not lo <= v <= hi:
        raise ValueError(f"{name} 需为 {lo} 到 {hi} 的整数")
    return v
