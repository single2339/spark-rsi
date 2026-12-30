# Spark RSI 中文使用指南

[仓库首页](README.md) · [历次实验](README.spark.md) · [引擎参数说明](docs/spark-engine.md) · [单请求瓶颈分析](docs/spark-single-stream-rsi-009.md)

Spark RSI 用两台 DGX Spark 对照测试 TensorFold。控制器读取前几轮的测量结果和拒绝原因，再提出下一项改动。每轮固定模型、请求和评分规则，让候选与基线在同一组设备上比较。

| 想解决的问题 | 从这里开始 | 对服务的影响 |
|---|---|---|
| 上次补丁为什么没上线？ | [离线复核](#离线复核) | 只读仓库文件 |
| 多个请求怎样排队更快？ | [客户端调度](#客户端调度) | 发送请求，不重启 |
| 投机解码或 CUDA Graph 是否有收益？ | [引擎参数](#引擎参数) | 双机重载，服务会短时中断 |
| 单请求解码卡在哪个内核？ | [源码调优](#源码调优) | 实机剖析和二进制切换需要维护时段 |
| 引擎实验中断了怎么办？ | [停止与恢复](#停止与恢复) | 根据原实验的事务记录恢复双机 |

## 本地安装

使用有仓库读取权限的账号。控制端使用 macOS 或 Linux，Python 3.10 及以上。以下命令从新克隆的仓库开始。已有工作区可跳过前两行。

```bash
git clone --branch spark-rsi-mvp https://github.com/single2339/spark-rsi.git
cd spark-rsi
python3 -m venv .venv
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest -q
.venv/bin/python -m spark_rsi --help
.venv/bin/python -m spark_rsi.engine_code --help
```

本地测试检查控制逻辑。它不测 GPU 性能。下面的离线示例只用 Python 标准库，无需 SSH、模型或云端密钥。

## 离线复核

[solo-009](docs/spark-single-stream-rsi-009.md) 在两台 GB10 上运行 DeepSeek-V4.1-Flash-1017，使用双机张量并行（TP=2）。开发集显示，验证前向中最耗时的单个内核是 MoE 专家的 gate/up 投影。框架选出 TILEPAIR 补丁后，冻结候选，用 6 道独立中文开放问答做单请求对照。两版都用贪心解码，生成至自然结束。

| 独立测试指标 | solo-006 基线 | TILEPAIR 候选 |
|---|---:|---:|
| 完整验证耗时（ms/轮） | 29.172 | 29.237 |
| 完整解码步骤（ms/轮） | 32.27 | 32.35 |
| 实际提交 token/轮 | 1.8887 | 1.8887 |
| HTTP 单请求解码（token/s） | 58.334 | 58.071 |
| HTTP 端到端（token/s） | 55.428 | 55.199 |

**该轮保留 solo-006。** 两版的 888 个 token ID 全部一致，但候选解码速度下降约 0.45%。下例从两份独立回放逐题比对 token ID，再读取[独立测试结论](runs/spark-solo-009/decision.json)。它不会重新执行推理。

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

root = Path("runs/spark-solo-009")
decision = json.loads((root / "decision.json").read_text())

def replies(arm):
    path = root / arm / "wall-independent" / "profile.json"
    rows = json.loads(path.read_text())["head"]
    return {row["request"]: row["reply"] for row in rows if "reply" in row}

baseline = replies("TRACE")
candidate = replies(decision["selected"])
assert len(baseline) == 6 and baseline == candidate
print("逐项一致的 token ID 数", sum(map(len, baseline.values())))
for key, name in [("A", "solo-006"), ("B", decision["selected"])]:
    wall, score = decision["wall"][key], decision["scores"][key]
    print(name, f'{wall["verify_ms"]:.3f} ms/轮',
          f'{wall["committed"] / wall["rounds"]:.4f} token/轮',
          f'{score["tps"]:.3f} token/s')
print("质量通过", decision["quality"], "晋级", decision["qualified"])
PY
```

- **每轮提交量**按输出长度的实际增量计算。每题首个 token 在验证循环之前生成。扣除这 6 个 token 后，467 轮共提交 882 个 token。提交量包含目标模型给出的 token，不能直接当作草稿接受数。
- **解码速度**按首个与末个流式内容块之间的时间计算。端到端速度还计入等待首个 token 的时间。并发批次的总吞吐不能代表单请求速度。
- **120 token/s 的条件**是在提交量不变、忽略额外开销时，每轮完整解码最多用约 15.74 ms。完整步骤还包括草稿生成等工作。两台机器并行执行，不能把两个节点的内核时间相加来估算延迟。

## 连接双机

仓库保存了原实验环境的配置。换机器时先核对以下内容。

1. 检查[客户端配置](domains/spark/config.json)和[引擎配置](domains/spark/engine-config.json)。确认 `hosts` 依次为主节点和工作节点，`endpoint` 指向主节点服务，`model` 与实际模型一致。
2. 确认控制机能用 SSH 密钥非交互登录两台设备。检查[设备环境记录](docs/spark-environment.md)和[远端适配器](spark_rsi/engine_remote.py)中的容器、路径和启动约定。仓库不包含模型权重和可直接部署的完整引擎环境。
3. 先执行只读盘点。核对输出目录中的 `inventory.json` 后，在服务空闲时运行 `smoke`。后者会发送真实请求。

```bash
stamp=$(date +%Y%m%d-%H%M%S)
.venv/bin/python -m spark_rsi inventory --out "runs/inventory-$stamp"
```

```bash
.venv/bin/python -m spark_rsi smoke --out "runs/smoke-$stamp"
```

以下命令从仓库根目录执行。每次新实验都使用新目录。不要让其他控制机或外部流量同时占用这对设备。

## 客户端调度

只调整最大在途请求数和队列顺序。默认从单并发、先进先出开始。测量包含排队时间。使用[客户端任务集](domains/spark/workloads.json)。

```bash
client_run="runs/client-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m spark_rsi evolve --out "$client_run" --rounds 2 --repeats 3
```

搜索完成后执行一次 `.venv/bin/python -m spark_rsi audit --out "$client_run" --repeats 3`。审计会封存本次实验。需要恢复初始客户端策略时，执行 `.venv/bin/python -m spark_rsi rollback --out "$client_run"`。它只修改本地策略状态。

## 引擎参数

**请预留维护时段。即使只运行 `engine-check`，框架也会重载模型并恢复原容器。** 先完成[双机检查](#连接双机)，再按顺序运行。下面两段命令使用同一个终端。

```bash
check_run="runs/check-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m spark_rsi engine-check \
  --config domains/spark/engine-config.json --tasks domains/spark/engine-workloads.json \
  --out "$check_run"
```

确认检查成功且原服务已恢复，再启动参数搜索。默认固定客户端并发为 4，按先进先出调度。每轮从 `parallel`、`drafts`、`graphs` 和适用的 `fix_k` 中选一项修改。

```bash
engine_run="runs/engine-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m spark_rsi engine-evolve \
  --config domains/spark/engine-config.json --tasks domains/spark/engine-workloads.json \
  --out "$engine_run" --rounds 2 --repeats 2
```

先查 `engine-state.json` 中各轮通过或拒绝的原因，再看 `recommended-engine-profile.json`。默认 `minimum_gain=0` 时，[引擎评分器](spark_rsi/engine_evolve.py)要求平均配对有效吞吐增益大于零。任务正确性、延迟目标、内存、缓存状态、文本、token 指纹与工作量仍须通过检查。客户端调度有单独的门槛。

搜索使用进化集和验证集。最终候选还要通过一次独立测试。框架在退出时恢复原容器，推荐文件不会触发部署。详见[参数范围、评分和证据文件](docs/spark-engine.md)。

## 停止与恢复

运行中可在另一个终端进入仓库，把 `engine_run` 设为实际实验目录，再执行 `touch "$engine_run/STOP"`。控制器会在下一轮开始前停止，当前的重载或测量仍会继续。

如果控制机断电或连接中断，先确认原控制进程已经退出。保留原目录和 `engine-transaction.json`。恢复连接后，将 `interrupted_run` 设为发生中断的目录。检查阶段中断时用 `check_run`，搜索阶段中断时用 `engine_run`。

```bash
.venv/bin/python -m spark_rsi engine-restore \
  --config domains/spark/engine-config.json --tasks domains/spark/engine-workloads.json \
  --out "${interrupted_run:?请先设置中断实验的原目录}"
```

检查事务中的 `phase` 是否为 `restored`，并确认服务能响应请求。恢复失败时保留事务和日志，先排查双机状态。恢复成功后用新目录启动下一次引擎实验。

## 源码调优

[源码控制器](spark_rsi/engine_code.py)提供各阶段命令。单请求实验还需要对应的测量脚本、完整 TensorFold 源码、构建镜像、Zig 和 CUDA 工具链。只克隆仓库可以复核归档结果，无法直接重建原双机环境。

1. **定位瓶颈。** 用 `profile` 采集两个节点的数据，区分验证前向、通信等待和完整解码。单独关闭逐层计时再测速，避免把计时开销算作改进。
2. **提出改动。** 用 `propose` 根据开发集数据和历史反馈生成补丁。叠加已有改动时用 `compose`。solo-009 的[逐轮脚本](runs/spark-solo-009/loop.py)从已审查的候选中选择下一项。可查看 [TILEPAIR 增量补丁](runs/spark-solo-009/TILEPAIR/increment.patch)。
3. **构建与对照。** 用 `build` 构建并核对二进制，用 `compare` 对照原版与候选。单请求实验还要逐题比较完整 token ID 序列，核对 HTTP 文本、用量和停止原因。
4. **冻结候选。** 只用开发结果选候选，再按[预定协议](runs/spark-solo-009/protocol.json)在未参与提案的题目上交替运行基线与候选。质量失败或速度未提高时保留基线。查看[发布决定](runs/spark-solo-009/release-decision.json)和[服务检查记录](runs/spark-solo-009/final-health.json)。

历史报告保留了当时的实验路径。Git 只收录部分测量记录和补丁。开始新研究时请另备未用于调优的独立题目，不要反复用已公开的测试结果筛选候选。

## 与上游 RRSI 的关系

上游 [RRSI](https://regularized-rsi.com/) 固定模型权重，迭代修改智能体的运行程序。它限制每轮改动规模，记录成败历史，并用固定评测选择候选。Spark 分支把这些做法用于推理调优，以真实双机测量决定是否接受改动。

运行 Spark 实验使用 `python -m spark_rsi`。研究上游算法使用 `rrsi.py`，按[英文安装说明](README.md)配置模型和运行环境。上游提供[编程](domains/coding/README.md)、[工作区](domains/workspace/README.md)和[工程设计](domains/eng/README.md)三个任务域，依次用 `smoke` 检查环境、`baseline` 建立基线、`run` 执行迭代、`status` 查看进度。许可证见 [LICENSE](LICENSE)。
