# DGX Spark 自进化调优框架

[中文使用指南](README.zh-CN.md) · [引擎参数与恢复](docs/spark-engine.md) · [客户端调度](#客户端调度的适用范围)

## TensorFold 实验记录

以下按时间倒序记录。各条中的服务版本、配置和测试结果均以该轮实验结束时为准。

双机单请求验证中，最耗时的内核是 MoE gate/up。独立中文问答解码由 58.33 变为 58.07 token/s（-0.45%）。当前服务为 solo-006。[关键路径、逐轮补丁与独立实测](docs/spark-single-stream-rsi-009.md)

独立中文问答中，SHUFFLE 的单请求解码为 55.36 token/s，solo-006 为 55.47 token/s（-0.19%）。该轮保留 solo-006。[小窗口 MoE 分组与独立实测](docs/spark-single-stream-rsi-008.md)

上一轮用相同前缀诊断 solo-006 的首位草稿错误。独立题的首位命中率从 61.70% 变为 61.94%，解码从 58.03 变为 57.91 token/s。该轮保留 solo-006。[原因诊断、实测与回滚](docs/spark-single-stream-rsi-007.md)

以 solo-005 为基线追踪草稿拒绝位置并实测三个引擎补丁。冻结候选在独立题上的每轮接受数为 0.880，基线为 0.835。解码为 57.73 与 57.34 token/s。该轮上线 solo-006。[拒绝位置、双机对照与回滚](docs/spark-single-stream-rsi-006.md)

本轮拆分了 solo-004 的单请求专家计算，对耗时最多的 gate/up 内核实测 3 个源码候选。独立题生成由 55.76 到 56.00 token/s。该轮上线 solo-005。[逐核实测、数值核验与回滚](docs/spark-single-stream-rsi-005.md)

本轮以 solo-003 为对照，共实测四项源码改动。通过晋级的预取补丁在独立题上的生成速度为 59.51 token/s，同轮基线为 59.42 token/s。该轮上线 solo-004。[双机瓶颈、逐轮实测与恢复](docs/spark-single-stream-rsi-004.md)

上一版本为 solo-003。单请求草稿计算最多三步，独立中文题生成速度由 51.85 增至 55.56 token/s（+7.16%），历史题由 52.47 增至 57.04 token/s（+8.71%）。[实验、正式服务测速与回滚](docs/spark-single-stream-rsi-003.md)

上一个版本 solo-002 基于 035。单请求中文长答的新独立题由 49.90 增至 50.11 token/s（+0.40%），历史题由 52.28 增至 52.30 token/s。两台 Spark 的启动配置和回滚已核验。[双机实验、发布与回滚](docs/spark-single-stream-rsi-002.md)

此前部署 035 时，四并发短题吞吐较原版提高 17.1%，长短混合题提高 22.1%，单并发短题下降 4.4%。[线上版本、端到端延迟与回滚](docs/spark-035-production.md)

第 045 轮按实际路由缩小预填充专家 CUDA 网格。训练提升 3.19%，验证下降 13.41%，新独立测试下降 0.87%，保留 035。本轮独立吞吐为原版 4.754、035 为 5.868 个有效请求/秒，达到原版的 1.234 倍。[引擎补丁、质量、双机实测和回滚](docs/spark-exact-expert-tiles.md)

第 044 轮对共享专家的压缩权重设置 CUDA L2 缓存窗口。训练 +2.80%、验证 -12.24%、独立 -1.26%，保留 035。本轮 035 实测 6.222、原版 4.940 个有效请求/秒。[权重复用、源码、双机质量和独立测试](docs/spark-shared-weight-cache.md)

第 043 轮让 TensorFold 只计算预填充最后一层会用到的专家行。训练提升 0.64%，验证提升 5.25%，新独立集回退 2.69%，保留 035。本轮独立有效吞吐为原版 4.638、035 为 6.050 个请求/秒，达到原版的 1.304 倍。[源码、质量验证、独立对照与回滚](docs/spark-final-expert-rows.md)

第 042 轮将每层六个路由专家裁为四个，仅用于草稿。接入原生 KV 缓存和 DSpark 后，新独立集的生成阶段从 677 ms 降至 580 ms，完整目标验证另需 480 ms。维持 035，其本轮实测为 5.548 个有效请求/秒，部署原版为 4.335。[源码、质量、完整耗时与回退](docs/spark-sparse-draft.md)

第 041 轮让同一预填充层的长请求复用已转换的路由权重。完整服务训练提升 2.56%，验证和新独立测试分别回退 4.41% 和 1.99%。保留 035，其本轮独立吞吐为 5.418 请求/秒，原版为 4.190。三组真实解码轨迹中，精确复用专家输出可省下的整段专家权重均为零。[双机路由实测与服务质量](docs/spark-router-reuse.md) · [浅层自草稿的成本与验证](docs/spark-shallow-draft.md)

第 040 轮把贪心验证的词表交换缩到每行 8 字节。相对 035，训练回退 0.84%，验证提升 3.29%，新独立集提升 8.75%，因此保留 035。新独立集上 035 为原版的 1.170 倍。在第 039 轮历史请求上，双机仅读取一次预先确定的权重，较慢一台即用时 192.9 ms，该批次的五倍整批预算为 184.3 ms。[服务补丁、权重读取与质量核对](docs/spark-target-argmax.md)

第 039 轮把每层四次专家输出 AllGather 合成一次，实测了复制和按 rank 跨度直读两种实现。复制版在训练中提升 0.17%，验证回退 3.58%。保留 035，本轮新独立集上有效吞吐为 5.338 请求/秒，部署原版为 4.341。[源码、分组实测和双机恢复](docs/spark-flat-expert-gather.md)

第 038 轮将四个请求拆成两个组，实测 TensorFold 专家计算与另一组的预填充在双 CUDA 流上的重叠。新独立集上，035 为 5.822 个有效请求/秒，部署原版为 4.472，达原版的 1.302 倍。并行候选相对 035 回退 13.63%。[三种调度、独立测试与回滚](docs/spark-cohort-overlap.md)

第 036、037 轮分别实测注意力输出投影与专家 gate/up 内核。036 在独立请求上改变了输出 token，037 在服务验证集回退 3.34%。推荐版本仍为 035。[权重布局、双机阶段计时和服务判定](docs/spark-weight-layout.md)

第 035 轮合并了贪心短请求的首 token 输出头。相对 023，训练、验证和新独立测试分别提升 4.40%、2.61% 和 0.72%（配对平均）。同一独立集直接对照部署原版，有效吞吐为原版的 1.282 倍。[源码、独立测试与恢复记录](docs/spark-grouped-first-token.md)

第 034 轮在两台 Spark 上将 414 个提示 token 和 152 个后续输入放入一次目标前向。假设草稿全部正确且免费，目标验证仍用时 793 ms。同期训练服务的五倍预算为 356 ms。023 在独立服务请求上达到原版的 1.224 倍。[实际服务、目标前向和专家分项计时](docs/spark-joint-verification.md)

第 033 轮把短请求预填充的查询投影合并到同一个引擎内核。两台机器的 40 层投影逐位一致，服务训练提升 2.78%，验证回退 5.32%，保留 023。[代码、独立测试与双机回滚](docs/spark-grouped-prompt-query.md)

第 032 轮实测了解码权重预取和 48 行验证窗口。预取补丁在服务验证集回退 3.82%，保留 023。即使提前给出全部正确草稿，训练批的 48 行目标验证仍需 477 ms，高于五倍的整批预算。[双机实测、质量和回滚](docs/spark-decode-prefetch.md)

第 031 轮将 TensorFold 每请求的草稿余量从 2 增至 3。固定合批训练重放快 1.78%，四客户端服务训练吞吐下降 6.54%，保留 023。独立请求同时对比了 023 和部署原版。[配对实测与五倍带宽预算](docs/spark-draft-grant.md)

第 030 轮在两台 Spark 上实测 Engram 表行去重。训练输入的读取器约快 1.62 倍，完整服务训练集回退 1.75%，保留 023。[表行读取、质量和回滚记录](docs/spark-engram-compact.md)

第 029 轮实测了裁掉草稿 EOS 后验证行的引擎补丁。两组共消除 12 行多余计算，验证集四对均回退，保留 023。[解码轨迹与服务对照](docs/spark-verifier-eos.md)

第 028 轮的路由专家 down 投影通过逐位验证。四请求训练和验证有正收益，独立测试回退 1.00%，推荐版本仍为 023。[完整请求计时与双机结果](docs/spark-routed-down.md)

第 027 轮的 40 层路由专家 CUDA 内核、质量核对与双机服务对照见[路由专家投影实验](docs/spark-routed-gate.md)。

源码调优入口为 `python -m spark_rsi.engine_code`。控制器采集双机解码剖面，让模型提出局部补丁，在隔离目录编译，再用两台设备对照原版。每轮保存质量检查、晋级判定和原容器恢复记录。[源码实验运行说明](docs/spark-code-first-run.md) · [解码热点和第二轮实测](docs/spark-code-shared-expert.md)

预填充通信补丁使用 `propose --target prefill-gather`。完整负载对照和专家权重统计见[预填充与权重复用实验](docs/spark-prefill-gather.md)。

跨请求预填充的 `prefill-batch` 提案使用两台 Spark 的逐层重放数据。已编译的专家计算补丁、两组负载及其计时边界见[合并预填充实验](docs/spark-packed-prefill.md)。 16 行 gate/up CUDA 内核的双机逐层校验和完整请求对照见[专家预填充内核实验](docs/spark-prefill-short-gate.md)。

按请求调整神经草稿长度的补丁、失败请求复测和独立对照见[自适应草稿长度实验](docs/spark-adaptive-depth.md)。 双机注意力投影的耗时分解与源码对照见[输出投影实验](docs/spark-output-projection.md)。

专家路由的逐层重复读取量、三种 CUDA 调度候选和双机对照见[专家权重与工作列表实验](docs/spark-expert-worklist.md)。 64 列专家内核、寄存器约束和首段草稿验证的双机结果见[寄存器与预填充实验](docs/spark-expert-registers.md)。 新一轮测试覆盖跨请求查询投影、真实内存带宽和五倍目标的专家读取预算。[双机结果](docs/spark-query-projection.md)

024 的注意力通信候选在验证集回退，025 的专家输出免复制候选在独立测试回退。双机预热剖面、五倍时间预算与新的热点提案入口见[分组预填充计时](docs/spark-warm-prefill.md)。

当前推荐版本为 [035](domains/spark/patches/grouped-greedy-prompt-head/candidate.patch)，使用[对应引擎参数](domains/spark/patches/grouped-greedy-prompt-head/profile.json)。父版本 023 在 022 上增加自适应神经草稿窗口，并将目标验证器设为 20 行。两台设备的服务在实验结束后恢复部署原版。[023 源码](domains/spark/patches/grouped-gather-adaptive-draft/candidate.patch) · [023 引擎参数](domains/spark/patches/grouped-gather-adaptive-draft/profile.json) · [端到端实测与波动](docs/spark-prefill-collectives.md)

022 在 008 的基础上合并预填充专家输出的 NCCL 调用。小幅正增益的筛选、双机独立测试和原版对照见[预填充通信与并行解码](docs/spark-prefill-collectives.md)。可构建源码包见[022 晋级补丁](domains/spark/patches/grouped-moe-allgather/candidate.patch)。

原生 Markov 第二候选、实际目标验证窗口与跨轮缓存预算见[双机草稿分支实验](docs/spark-draft-branches.md)。

宽验证窗口的 AOT 路由补丁经过双机实测。完整请求结果和逐层权重访问量见[16 行与 24 行验证窗口](docs/spark-wide-verify.md)。

服务端多请求预填充使用同一专家补丁生成完整回答。原生驱动核验、API 对照和构建命令见[双机多请求预填充](docs/spark-grouped-service.md)。

已接入真实双机参数变更：引擎 stream 数、DSpark 投机解码、CUDA Graph。
客户端固定，候选执行实际容器重建与模型重载。质量验证、独立测试、失败恢复均作用于真实引擎。
详见 [引擎模式运行说明](docs/spark-engine.md) 和 [首次引擎实验](docs/spark-engine-first-run.md)。

以下保留最初客户端调度模式的说明。客户端 `rollback` 不用于恢复引擎，请使用 `engine-restore`。

基于官方 `google-research/rrsi`，起始提交 `be50316e1db05914068a973f322770ef08ed7ba1`。
本地控制器连接已有 TensorFold 双机服务。无需下载模型、安装远端依赖或重启引擎。

已完成真实双机闭环验证，20 项测试通过。首次候选未达到最终留出测试的发布门槛，已回退。
详见 [环境检查](docs/spark-environment.md) 和 [首次实验报告](docs/spark-first-run.md)。

## 客户端调度的适用范围

- 只读采集两台 Spark 的 GPU、内存、网卡、RoCE、容器镜像与启动参数。
- 使用现有 DeepSeek-V4.1-Flash-1017 产生结构化调优提案。
- 演化请求调度策略：最大并发 1/2/4、FIFO/短输入优先。
- 串行执行候选实验。同一个批次的全部请求有共同到达时刻，TTFT/E2E 包含本地排队。
- 每轮只修改一个字段，直接复用 RRSI 的 `edit_budget`。提案读取已接受和被拒绝的实验历史。
- 固定评分器控制质量、SLO、输出一致性、token 数、缓存状态、内存和最小收益。
- 接受后保存策略。后续轮次从新策略继续。支持完整轮次的断点恢复、停止和回退。

这是 **RRSI 思路下的有界调度策略进化**，不是官方论文的完整复现。
硬件实验采用独立的严格收益门槛；未复用官方按 policy token 计价的选择规则。
客户端模式只调整请求调度。上述实验没有验证跨模型、跨硬件的迁移收益。
`best_policy.json` 是本客户端批处理入口使用的策略，不会自动改变已有服务或其他客户端。

## 快速运行客户端实验

从此仓库根目录运行，Python 3.10+。运行时仅使用标准库。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install pytest
.venv/bin/python -m spark_rsi inventory --out runs/spark-discovery
.venv/bin/python -m spark_rsi smoke --out runs/spark-smoke
.venv/bin/python -m spark_rsi benchmark --out runs/spark-baseline
.venv/bin/python -m spark_rsi evolve --out runs/spark-evolve --rounds 2 --repeats 3
.venv/bin/python -m spark_rsi audit --out runs/spark-evolve --repeats 3
.venv/bin/python -m pytest -q
```

默认提案器调用本地现有模型，先提案再测量，不与计时实验重叠。
`--proposer grid` 使用有限枚举，适合验证流程和作为对照。
访问局域网接口时绕过本机 HTTP 代理。SSH 使用已有密钥，用户名为 `nash`。
代码不读取、保存或传输 SSH 密码。

恢复：在尚未最终审计的同一个输出目录重新运行 `evolve`。
已完成轮次不会重跑；中断轮次重新测量，避免把不同时间的半轮实验拼接。
配置、任务、初始知识或控制器代码变化时，必须新建实验目录。

```bash
# 在下一轮开始前停止；恢复前移除此标记。
touch runs/spark-evolve/STOP
# 恢复初始请求调度策略。原始证据与被接受历史保留。
.venv/bin/python -m spark_rsi rollback --out runs/spark-evolve
# 使用已保存的策略执行固定批次。
.venv/bin/python -m spark_rsi benchmark --policy runs/spark-evolve/best_policy.json --out runs/spark-best
```

最终 `audit` 只执行一次，之后封存该实验，不再把测试结果反馈给进化循环。
测试任务是代码层面的隔离，不是权限隔离。第一版不向提案模型发送测试集。

## 实验口径

`domains/spark/config.json` 是固定实验协议，不是候选可修改文件。
示例 SLO 为 TTFT 15 秒、E2E 30 秒，最小收益为 10%。这些是演示门槛，尚未由生产需求标定。

`workloads.json` 分为 smoke/train/validation/test。
当前是短文本与结构化输出的合成任务，只验证流程，不能代表长上下文、工具调用和真实生产流量。
不使用 `ignore_eos`，不缩短输出或改变思考模式换取分数。
每个测量组前执行同样的全任务预热；比较中缓存 token 数不同就拒绝候选。
这是暖缓存测试，不报告冷缓存收益。

每组默认 3 次重复，顺序为 AB、BA、AB。
在 train 与 validation 都达到以下条件时才接受：

1. 所有请求正确且满足示例 SLO，无内存监控故障。
2. 同任务的文本、输入和输出 token 数、缓存 token 数一致。
3. 配对相对 goodput 增益的均值，减去两倍标准误后，超过最小收益门槛。

第 3 条是小样本保守启发式。引擎实验把最小收益设为零时，以严格大于零的配对平均增益进入下一阶段，同时记录该启发式下界。晋级仍要求质量、SLO、验证集和独立测试全部通过。
反复搜索仍有选择偏差，因此保留一次性最终测试。
每请求保存原始文本、finish reason、usage 和 TensorFold 元数据。
TTFT 从第一个非空内容块计算，不将 role-only 块计为首 token。
TPOT 用实际 output token 数计算；SSE 可合并多 token，客户端 TPOT 仅作近似，不报告精确逐 token ITL。
小样本的 P95 接近最大值，不能视为可靠的生产尾延迟估计。

## 客户端实验的设备保护与限制

- 实验前要求服务空闲且两台机器的 MemAvailable >= 3.5 GiB。
- 计时阶段每秒采集内存。低于下限后停止排队任务的提交，已执行请求会完成或超时。
- 不会自动杀死服务，不替代设备已有的 memguard。
- 使用本地文件锁防止同一个控制器同时操作这对设备；无法阻止其他电脑提交请求。
- 应在独占测试时段运行。空闲检查存在竞态，不能证明整个实验无外部干扰。
- 当前模型约占每台 100+ GiB，因此第一版不加载第二份模型。

## 目录

| 路径 | 用途 |
|---|---|
| `spark_rsi/remote.py` | 只读 SSH 盘点与内存采样 |
| `spark_rsi/bench.py` | 固定请求、SSE 测量、质量检查 |
| `spark_rsi/evolve.py` | 提案、对照实验、筛选、版本状态 |
| `domains/spark/KNOWLEDGE.md` | 从用户 skill 提炼的有条件诊断知识 |
| `domains/spark/config.json` | 已发现设备与固定实验约束 |
| `runs/<run>/state.json` | 基线、当前策略、接受/拒绝历史 |
| `runs/<run>/round-*/` | 提案、逐请求原始结果与筛选算式 |
| `runs/<run>/audit/` | 封存的最终测试 |
| `docs/spark-environment.md` | 本次实际设备检查结果 |

## 从客户端调度转到引擎调优

调整 `parallel`、`drafts`、`graphs` 或 `fix_k` 时，请按[引擎参数指南](docs/spark-engine.md)预留维护时段，验证双机重载与恢复。
要定位单请求解码瓶颈，可从[验证前向分解与源码对照](docs/spark-single-stream-rsi-009.md)查看两端的内核耗时、提交量和独立测试结果。

若要验证调优器本身的自进化，需要额外准备未见过的模型/负载任务，在相同 GPU 时间预算下比较新旧搜索策略。
单次合成任务提速不能支持这个结论。
