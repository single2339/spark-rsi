# TensorFold 原生第二草稿分支实验

2026-12-10。两台 DGX Spark 以 TP=2 运行 DeepSeek-V4.1-Flash-1017。RSI 在上一轮读入训练数据，提出在原生 DSpark 草稿器的 Markov 打分后取全局第二名。本轮编译两个诊断版本，先记录草稿器的全部选择，再记录两个 rank 实际执行的目标验证窗口。[模型提案](../runs/spark-code-020/next-proposal.json) · [最终诊断补丁](../runs/spark-code-021/verified/trace.patch) · [构建散列](../runs/spark-code-021/verified/trace-build.json)

## 新研究负载的服务吞吐

对上一轮已晋级的 008 版和部署原版做四轮 AB/BA。保持同一模型、四请求 FIFO 和自然 EOS。原版使用线上 `graphs=1`；008 使用 `graphs=0`、短时合批和跨请求合并预填充。每版每轮均生成 47 个 token。两版按请求逐项核对完整文本、停止原因、token 指纹和缓存计数，所有缓存命中计数均为零。四轮配对吞吐分别提高 38.65%、41.32%、34.67% 和 23.17%，平均 **34.45%（1.345×）**。这个结果属于 008 的整套改动。第二草稿分支仅在诊断二进制运行。[协议及构建](../runs/spark-code-021/research-endpoint/protocol.json) · [配对结果](../runs/spark-code-021/research-endpoint/decision.json) · [双机恢复](../runs/spark-code-021/research-endpoint/final-health.json)

| 四轮均值 | 部署原版 | 已晋级 008 |
|---|---:|---:|
| 满足质量和延迟要求的请求/秒 | 2.754 | 3.703 |
| 四个完整请求的耗时 | 1.453 s | 1.084 s |
| 每轮 P95 首 token 延迟的均值 | 1.038 s | 0.719 s |
| 每轮 P95 端到端延迟的均值 | 1.452 s | 1.083 s |

## 怎样测第二分支

SpecInfer 使用目标模型验证候选 token 树，Sequoia 提供针对硬件成本选择树结构的公开实现。本轮复用 TensorFold 已加载的草稿权重和双机汇集内核，在引入树形 KV 写回之前先测可获得的正确 token。[SpecInfer 论文](https://arxiv.org/abs/2305.09781) · [Sequoia 源码](https://github.com/Infini-AI-Lab/Sequoia)

在真实解码起点，探针先用原生 Markov 打分和跨机汇集重放整条首选路径，要求每一步与正常执行相同。在检验某一步时，只把首选 token 在所属 rank 上的该行 logit 置为负无穷。原生内核重新加上相同的 Markov 偏置，两端再次汇集并取最大值。取得全局第二名后，后续每一步都以这条分支自己的前缀为条件。探针在返回前恢复原始 logit 和草稿数组。全部对照均核对目标模型自然停止时的完整 token 序列。[探针实现](../runs/spark-code-021/branch.zig) · [输出与排名核对](../runs/spark-code-021/evaluate.py)

调度器会裁剪神经草稿，还可以用历史匹配替换部分 token。探针在两端记录目标模型实际收到的每个窗口，逐个比对 slot、位置和 token。计算增益时计入原版在首次失配处给出的正确 token，也计入 EOS。在固定 20 行预算下，额外分支只能占用同一轮的空余行。训练阶段在最小分差、最低置信度、不同阈值和分支长度中选择策略，同分时选择额外验证行最少的策略。允许关闭分支。独立任务沿用冻结策略。[窗口记录](../runs/spark-code-021/verified/window.zig) · [策略选择与独立测试](../runs/spark-code-021/verified/measure.py) · [逐轮预算](../runs/spark-code-021/verified/row_budget.py)

训练组有 29 个含草稿的窗口，还有一个仅验证待提交 token 的窗口。引擎实际验证 133 个草稿 token，接受 125 个。离线计数与引擎计数一致。扣除每个请求预填充时给出的首 token，10 轮合计提交 152 个。唯一一个在真实回答结束前失配的窗口，由原版直接补出 EOS。训练选择关闭第二分支。若只统计草稿器生成的全部位置，阈值搜索会报告可多提交 3 个 token；实际目标窗口核对排除了这项收益。[完整草稿回放](../runs/spark-code-021/train/summary.json) · [实际验证窗口](../runs/spark-code-021/verified/train/result.json) · [逐轮结果](../runs/spark-code-021/verified/train/row-budget.json)

## 固定窗口的独立核验

“第二候选上限”允许事后选中最好的分叉点。“任意草稿上限”进一步允许所有草稿都正确。两列都固定真实起点和窗口宽度，计入正常的纠错 token；它们是新增提交量的上限。冻结的在线策略在下面四组均关闭第二分支。

| 负载 | 实际窗口数 | 预填充后实际提交 token | 第二候选上限 | 任意草稿上限 |
|---|---:|---:|---:|---:|
| 训练 | 30 | 152 | 0 | 0 |
| 已退役独立集 | 17 | 74 | 1 | 16 |
| 已退役验证集 | 17 | 71 | 4 | 13 |
| 新的研究分析题 | 13 | 43 | 2 | 2 |

新的研究题包括配对延迟降幅、实验笔记摘录、对照组识别和重复测量的中位数。原版 API 四题都通过预先写好的答案检查。探针两次运行均逐 token 复现原版的 47 个输出 token，包含 4 个 EOS。该组覆盖四个短任务。[题目与答案规则](../runs/spark-code-021/research.json) · [原版完整回答](../runs/spark-code-021/research-original.json) · [新研究题的逐轮核验](../runs/spark-code-021/verified/research/row-budget.json)

框架已加入离线核验入口。它核对两端实际验证窗口、全局第二候选路径、参照回答及每个请求的连续提交位置，直到自然结束。上表可以从保存的原始记录重新生成。

```sh
.venv/bin/python -m spark_rsi.engine_code audit-drafts \
  --timings runs/spark-code-021/verified/research \
  --reference runs/spark-code-021/research-base \
  --out runs/spark-code-021/verified/research/ceiling.json
```

## 五倍目标的权重读取预算

训练批次的原版耗时中位数为 1.743 秒，五倍目标为 348.6 毫秒。按两个 rank 各自的权重文件逐段核验，每端 40 层、15,400 个专家条目共含 46,200 个互不重叠的压缩投影。每个专家的实际文件字节数都与路由计价一致。[原版计时](../runs/spark-code-006/budget/production.json) · [两端存储核验](../runs/spark-code-021/storage.json)

以下是训练路由上的条件下界。假设沿用原压缩投影、每次读取被选专家的完整权重、每轮内对所有同用专家的行只读取一次。按 DGX Spark 标称的 273 GB/s 峰值计算。假设每个 rank 在每一轮开始时可以免费取得 128 MiB 有用权重，本机查询到的 GPU L2 容量为 24 MiB。每轮至少服务一个不同的真实输入位置，因此还可以用这些位置各自最小的权重字节数约束轮数。把每个可行轮数都算一遍，取最有利结果。[计算程序](../runs/spark-code-021/cache-budget.py) · [原始预算](../runs/spark-code-021/cache-budget.json) · [设备带宽校准](../runs/spark-code-020/bandwidth.json) · [NVIDIA 规格](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)

| 单请求每轮上限 / 全批行上限 | 先预填充再解码，专家读取下界 | 允许提示与解码理想重叠，专家读取下界 |
|---|---:|---:|
| 6 / 16 | 484.1 ms | 408.8 ms |
| 9 / 20 | 425.7 ms | 350.4 ms |
| 16 / 32 | 366.3 ms | 291.0 ms |
| 32 / 64 | 311.8 ms | 236.5 ms |

最后一列把所有与解码重叠的提示专家权重都免费计入，只另外收取提示专属权重的读取量。表内省略注意力、通信和所有运算耗时。在现有 9/20 窗口及上述权重访问方式下，单独提高分支命中率无法达到这批训练输入的五倍目标。更宽窗口、不同权重访问方式和其他输入需另行测量。


## RSI 的下一次提案与实测

读入训练窗口结果后，本地模型选择检查专家实际接收的旋转输入。假设某个压缩投影的输入整行恰好为零，或同一专家的所有活动行在同一 K 维区间全为零，则有机会跳过对应的乘法和权重读取。本轮在已晋级的分组预填充源码上编译只读探针。采样位置在 gate/up 旋转和激活后的 down 输入生成之后，读取三组实际 FP16 缓冲区。正零、负零均计为零。[模型原始提案](../runs/spark-code-021/next-proposal.json) · [诊断实现](../runs/spark-code-021/sparsity/certificate.zig)

训练组每台扫描 64,991,360 个 16 元素块，独立研究组每台扫描 59,808,000 个。两台机器、两组输入、三种投影均有 **0 个全零块、0 个全零行**，也没有非有限值。两组分别逐 token 复现了 156 和 47 个输出。这项假设在被测负载上无法省下专家权重读取。探针只用于判断机会，计时不计入服务吞吐。RSI 收到训练反馈后拒绝了跳过专家输入的候选；它在给定证据中没有选出能支撑五倍目标的新补丁。[训练计数](../runs/spark-code-021/sparsity/train/result.json) · [研究组计数](../runs/spark-code-021/sparsity/research/result.json) · [训练反馈决定](../runs/spark-code-021/sparsity/feedback.json)

本轮保留 008 为已晋级版本。全部切换事务均核对两机已恢复原进程散列，优化租约已释放，服务健康。两个新诊断补丁都没有进入部署版本。[本轮决定](../runs/spark-code-021/decision.json) · [最终双机核验](../runs/spark-code-021/sparsity/research/final-health.json)
