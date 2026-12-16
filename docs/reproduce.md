# 离线复核与重跑条件

[首页](../README.md) · [实验设计](method.md) · [逐轮目录](../experiments/README.md)

## 在普通电脑上核对记录

使用 Python 3.10 或更新版本，在仓库根目录执行。两条命令只用标准库，无需网络、GPU、模型账号、权重或测试图片。

```sh
python -I -B -X utf8 tools/verify.py
python -I -B -X utf8 -m unittest discover -s client -p "test*.py" -v
```

[核验脚本](../tools/verify.py)逐项比对初始提示、计划、源码、外层回执、C 的反思时点与内容、模型锁定及最终回执，从答对数复算准确率。客户端测试使用模拟响应，检查传输格式和凭据隔离。正常归档应显示下列结果。

```text
B  10 rounds  113 source files  selected R10
C  10 rounds  199 source files  selected R10
A  6201/10000  62.01%  3.98s
B  8544/10000  85.44%  86.30s
C  8551/10000  85.51%  40.01s
```

源文件数量按轮次累计。脚本验证仓库中各项记录是否一致，不运行智能体生成的训练代码，也不重新执行隐藏测试。请保留 `.gitattributes` 中的字节保护规则，编辑器自动转换换行符会改变源码或计划的哈希。

## 有权重时核对模型

[SHA256SUMS](../results/final/SHA256SUMS) 对应三份最终 TorchScript。组织者在服务器上准备一个只读视图，将三个文件分别映射为 `A/model.ts`、`B/model.ts`、`C/model.ts`。将清单放在该视图根目录，在 Linux 上执行下列命令。

```sh
sha256sum --check SHA256SUMS
```

每个文件应显示 `OK`。进一步用[锁定清单](../results/final/selection.json)中的运行编号、轮次和哈希比对 [A](../results/final/A.json)、[B](../results/final/B.json)、[C](../results/final/C.json) 的原始回执。核对哈希不需要加载模型。

## 理解最终模型的依赖

源码目录使用两位轮次编号，运行时目录使用普通整数。例如 B 的第 3 轮代码在 `experiments/B/r03/src/`，当时的模型输出位于该组的 `runs/r3/`。B、C 的工作区互相独立。

| 最终提交 | 入口与依赖 |
|:---|:---|
| [A](../experiments/A/) | 原始 SmallCNN 训练脚本和日志。起点的 `metrics.json` 只保留允许共享的字段 |
| [B 第 10 轮](../experiments/B/r10/src/run_r10.sh) | `sh src/run_r10.sh` 训练 240 个 epoch，种子 7。[打包脚本](../experiments/B/r10/src/pack_r9.py)读取第 3 至 8 轮的 `ema.pt` 及本轮新权重，合成七模型候选。第 9 轮新权重未入选 |
| [C 第 10 轮](../experiments/C/r10/src/round10.py) | `python -u src/round10.py --out-dir /out` 通过[分支逻辑](../experiments/C/r10/src/gate10.py)组合第 5、6、9 轮的 `ema.pt`，并读取第 7、9 轮的 `model.ts` 进行一致性诊断 |

重建时需按各组历史恢复所依赖的检查点。只复制第 10 轮目录无法重建最终模型。各轮的 `command.sh` 是当时的提交记录，执行环境为隔离的 Linux 工作区 `/workspace`。输入来自 `/data/train.npz`、`/baseline` 与本组已有的 `runs/`，候选输出写入 `/out/model.ts`。请在隔离环境执行这些脚本。

## 部署沙盒需要什么

- **本地客户端**使用 [local_agent.py](../client/local_agent.py) 和 [drivers.py](../client/drivers.py)。客户端通过已配置并核验主机密钥的 SSH 别名 `rsi-train` 连接训练机，`RSI_SERVER_ROOT` 默认指向 `/opt/ml_rsi`。本批智能体调用由本地 Codex 完成。
- **训练机**的根目录下需有 [rsi_v4/](../sandbox/rsi_v4/)、`envs/mlrsi-py312/`、`template/data/` 和 `template/baseline/`。原环境采用 Linux、Bubblewrap、RTX 3090、Python 3.12.14 和 PyTorch 2.12.1+cu130。[环境记录](../protocol/environment.txt)用于版本核对。原始模板必须满足 [prepare.py](../sandbox/rsi_v4/prepare.py) 的哈希清单，包含起点权重、检查点和完整元数据。
- **外层评分**由 [gate.py](../sandbox/rsi_v4/gate.py) 和 [cage.py](../sandbox/rsi_v4/cage.py) 管理。归档中的默认队列串行分配空闲卡。本批后半程使用的服务器并行调度服务独立部署，未随仓库分发。
- **最终评分**使用独立主机。训练机上的 [admin.py](../sandbox/rsi_v4/admin.py) 通过 SSH 别名 `rsi-eval` 和变量 `RSI_EVAL_ROOT` 对接评测服务。仓库记录了[评分参数](../results/final/protocol.json)和[本批修正](../results/final/cpu_guard.diff)。私有评分服务、批次运维脚本、原始会话、样本和权重均留在仓库之外。

原始记录中的代码哈希标识当时部署的版本。归档中的客户端和服务器接口已将机器地址与私有路径替换成别名或环境变量，不能用其文件哈希替代历史部署哈希。20 次有效提交的源码快照则保留原始字节，可逐文件验证。
