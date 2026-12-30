# TensorFold 源码级 RSI 首次实验

2026-12-09，双 DGX Spark，DeepSeek-V4.1-Flash-1017，TP=2。原版和候选均使用 `parallel=8, drafts=1, graphs=0`，客户端固定并发 4、FIFO。线上原容器使用 `graphs=1`。

## 瓶颈

TensorFold 原生 `tf-dsv41-lanes --profile 2` 在两台设备同时采集解码阶段的 GPU 时钟。4 个进化任务生成 156 个 token，经历 13 轮解码，平均每轮 12.46 行。原生工具的 4 个输出 token 指纹与随后 API 测到的原版输出逐项相同。

| 每轮 GPU 时钟 | Head | Worker |
|---|---:|---:|
| MoE 专家阶段 | 39.43 ms | 39.46 ms |
| MoE 占该 rank 已计时段之和 | 67.47% | 67.53% |
| 两个 gather 阶段合计 | 3.61 ms | 3.35 ms |

两个 rank 并行执行。表中占比按各自的时钟计算。主 rank 的 CUDA 事件计时也把 MoE 排在首位，每轮 42.00 ms。时钟标记本身有开销。该阶段包含专家执行和相邻预取，本轮没有进一步分辨 gate/up 和 down 两个内核各占多少。首次 Nsight 采集没有返回 CUDA 事件，性能结论均来自后续无剖面的 API 对照。[双机剖面](../runs/spark-code-001/phases/profile.json)

## 候选和实测

控制器向双机上现有的 DeepSeek 模型提供了剖面、目标函数和可测试的分片方向。首个补丁新增了未使用的变量。模型根据审查反馈重新生成了补丁。修正版只修改 `exl3_experts.zig` 的 `decodeLaunches`。对 D=5120、每个 rank 的 I=1152、8–16 行的 gate/up 投影，把 K 分片从 4 调至 2。原有代码把同一分片数传给网格和内核。切换分片可能改变浮点累加顺序，仍需质量检验。[实测补丁](../runs/spark-code-001/proposal2/candidate.patch)

构建使用 worker 留存的生产源码、原构建镜像和 Zig 编译命令，在单独的目录和无网络容器中执行。未修改源码的对照构建也成功。worker 二进制与线上逐字节相同。head 的 ELF 代码段相同，完整文件有 11 个字节不同，均在只读数据中的 CUDA 编译器生成符号名称。实际对照使用线上原版的两个二进制。两台机器均核验候选二进制 SHA-256。[构建摘要](../runs/spark-code-001/builds.json)

| 指标 | 原版 | 补丁 |
|---|---:|---:|
| 平均有效吞吐，请求/秒 | 2.348 | 2.357 |
| 平均输出吞吐，token/秒 | 91.56 | 91.94 |
| 独立功能回归 | 3/3 | 3/3 |
| 进化集正确且满足延迟目标 | 8/8 | 8/8 |

两次配对增益为 +0.71% 和 +0.10%。平均增益 +0.41%，减去两倍标准误后的启发式下界为 −0.20%。框架拒绝补丁。独立功能回归已执行，原版和候选的文本、输出 token 数、token 指纹一致。进化集未达晋级条件，后续验证集及最终独立性能测试仍保留。实验退出时恢复了两台原容器，实查容器、镜像、配置摘要和运行中的二进制均与实验前一致。[配对判定](../runs/spark-code-001/experiment/train/decision.json) · [恢复核验](../runs/spark-code-001/experiment/final-health.json)

## 复用实验流程

仓库根目录执行 `.venv/bin/python -m spark_rsi.engine_code --help` 查看入口。四个阶段分别输出到独立的新目录。以下示例复用此次已审查的补丁。再次搜索前应准备新的独立任务，并保留已经使用的实验数据。

```bash
run=runs/spark-code-001
settings=runs/spark-engine-graphs-zero-002/recommended-engine-profile.json
py=.venv/bin/python

$py -m spark_rsi.engine_code profile --tasks "$run/workloads.json" --profile "$settings" --out runs/new-phases
$py -m spark_rsi.engine_code propose --timings runs/new-phases/profile.json --source "$run/upstream" --previous "$run/experiment" --out runs/new-proposal
$py -m spark_rsi.engine_code build --proposal "$run/proposal2" --out runs/rebuild
$py -m spark_rsi.engine_code compare --tasks "$run/workloads.json" --profile "$settings" --builds runs/rebuild/builds.json --out runs/new-comparison
```

首版源码映射覆盖 TP2 MoE decode。构建阶段复用当前 Spark 留存的 `root-cause/src` 和 `tf-native-root-cause-build` 镜像。提案阶段只接收进化集剖面、上一轮进化集与验证集的判定。比较阶段先对两版运行独立功能回归，再分级运行性能对照。测量时随实例挂载按内容散列保存的二进制。发生故障时由原事务控制器恢复。若控制器被强制终止，使用已有 `engine-restore` 命令，将 `--out` 指向存有 `engine-transaction.json` 的实际阶段目录。
