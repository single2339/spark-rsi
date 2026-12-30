# 两台 DGX Spark 上的 solo-003 单请求解码实验

使用 DeepSeek-V4.1-Flash-1017、TP=2 和相同的服务配置。目标为单个中文请求首 token 之后达到 120 token/s。所有 HTTP 请求串行发送，使用贪心解码、关闭思考、自然 EOS、零提示缓存命中。生成速率用所有请求的输出 token 数各减一再求和，除以首末内容事件之间的总时间。端到端速率计入首 token 等待。

## 瓶颈复测

九道开发题各测两遍，基线为 57.45 token/s，共 2482 个输出 token。按客户端时钟折算，每个目标验证轮用 32.79 ms，推进 1.88 个首 token 后的输出 token。保持此轮耗时，达到 120 token/s 需要每轮推进 3.93 个。保持当前推进量，则每轮最多可用 15.70 ms。[开发请求记录](../runs/spark-solo-004/solo-003/screen/result.json)

另外用相同版本的原生双机执行器重放前三道题，逐题核对服务 token 指纹、长度和停止原因。共 228 个验证轮。GPU 时钟给出的目标验证轮区间在两端均约 28.73 ms，其中 MoE 专家区间为 head 14.79 ms、worker 14.68 ms，占各自时钟区间之和的 51.5% 和 51.1%。两个 rank 同时工作。这些区间可能包含等待。计时未区分内存带宽与计算占用。[双机剖析](../runs/spark-solo-004/phases/profile.json) · [指标汇总](../runs/spark-solo-004/measurements.json)

## RSI 逐轮实验

本地提案模型在三个可编译的源码方向中选择，第二、三轮分别读入此前全部开发结果。每个候选都从同一份 solo-003 源码构建，在真实服务中预热和测速。每轮核对完整文本、token 指纹、用量、停止原因，然后恢复两台线上进程。六道独立题在选定候选后首次运行。相关开源实现也使用按命中调整草稿深度的方法，本轮实现保留了本机引擎原有的精确目标验证。[开源双 Spark 实现](https://github.com/raspy135/deepseek-v41-flash-dgx-spark-dual-adaptive/blob/main/docs/decode-dynamic-depth.md)

| 开发集源码版本 | 生成 token/s | 端到端 token/s | 验证轮数 | 草稿接受数 / 验证数 |
|---|---:|---:|---:|---:|
| solo-003 | 57.448 | 54.516 | 1308 | 1172 / 2144 |
| 先预取共享专家权重 | 57.453 | 54.451 | 1308 | 1172 / 2144 |
| 有两个可用草稿时至少验证两个 | 56.603 | 53.716 | 1259 | 1221 / 2673 |
| 连续命中至少两步后尝试五步草稿 | 57.046 | 54.039 | 1304 | 1176 / 2184 |

第一轮将窄验证窗口的 8 MiB L2 预取预算优先用于共享专家的 gate/up 权重。两端日志均确认执行。独立的原生重放中，该补丁的专家计时为 head 14.15 ms/轮、worker 14.08 ms/轮。第二轮节省 49 个验证轮，但每轮升至 34.58 ms。第三轮多验证了 40 个草稿，只多接受 4 个。所有开发回答与基线一致。[第一轮提案](../runs/spark-solo-004/round-1.json) · [第二轮反馈](../runs/spark-solo-004/round-2.json) · [第三轮反馈](../runs/spark-solo-004/round-3.json) · [冻结记录](../runs/spark-solo-004/selection.json)

## 独立测试与版本状态

冻结预取补丁后，按旧版、新版、新版、旧版的顺序测试六道新中文题，每次切换后预热。预先规定，若两个配对方向不一致，同一补丁再做一次完整 ABBA 后合并。最终每版有 12 个请求和 1868 个输出 token。逐对生成速度变化分别为 +0.16%, +0.13%。所有独立题均通过文本、指纹、用量、EOS 和零提示缓存核验。[冻结协议](../runs/spark-solo-004/protocol.json) · [独立实测](../runs/spark-solo-004/EXPERT_FIRST/confirm/result.json) · [最终决定](../runs/spark-solo-004/decision.json)

| 六道独立题 | solo-003 | 预取补丁 | 变化 |
|---|---:|---:|---:|
| 生成 token/s | 59.424 | 59.509 | +0.14% |
| 端到端 token/s | 56.643 | 56.739 | +0.17% |
| 平均首 token 等待（ms） | 138.6 | 137.5 | -1.0 |

按预设的正增益门槛上线 solo-004。复核了两台进程的镜像、二进制和配置。四请求并发回归通过。正式服务串行重跑三道历史题，每题两次，生成 57.67 token/s，端到端 54.82 token/s。head 上的 `~/.local/state/spark-rsi/deployments/solo-004/rollback.sh` 可以恢复 solo-003。[发布核验](../runs/spark-solo-004/release/live.json) · [上线复测](../runs/spark-solo-004/release/production-test.json) · [引擎补丁](../domains/spark/patches/solo-expert-prefetch-first/increment.patch)

## 第四轮：扩大窄窗口预取预算

原生复测显示，提前预取共享专家把两端专家阶段各缩短约 0.6 ms，同时路由阶段各增加约 0.5 ms。RSI 查看开发题和两个构建的双机时钟后提出扩大单次预取预算。候选保留 solo-004 的预取顺序，将同一个窗口的预算由 8 MiB 增至 12 MiB。[模型反馈](../runs/spark-solo-004/balance/proposal.json) · [增量补丁](../runs/spark-solo-004/balance/BUDGET12/increment.patch)

| 原生重放，每轮 ms | head 专家 | head 路由 | worker 专家 | worker 路由 |
|---|---:|---:|---:|---:|
| solo-003 | 14.786 | 0.649 | 14.683 | 0.636 |
| solo-004 | 14.153 | 1.133 | 14.084 | 1.159 |
| 12 MiB 候选 | 14.131 | 1.163 | 14.110 | 0.932 |

九道开发题按 solo-004、候选、候选、solo-004 的顺序执行。两版各计 18 个请求、2482 个输出 token，输出全部一致。预取预算增至 12 MiB 后，单请求生成由 57.542 降至 57.386 token/s（-0.27%），两次配对均回退。该候选在开发阶段淘汰，第二份独立题集保持封存。两台 Spark 已恢复 solo-004，进程哈希、镜像、启动配置、健康状态与回滚入口均已核验。[开发对照](../runs/spark-solo-004/balance/BUDGET12/confirm/result.json) · [双机时钟](../runs/spark-solo-004/balance/BUDGET12/phases/profile.json) · [最终线上核验](../runs/spark-solo-004/balance/final-health.json)
