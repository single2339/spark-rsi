# 合并预填充的专家权重与内核选择

两台 DGX Spark 以 TP=2 运行 DeepSeek-V4.1-Flash-1017。基线使用已晋级的 4 毫秒合批补丁、`parallel=8, drafts=1, graphs=0`。诊断重放四个真实训练请求，使用原来的 prompt 和自然生成长度。两端记录了每层实际选中的专家，四个完整回复的 token ID 与参照完全一致。[原始记录](../runs/spark-code-009/replay/profile.json)

| 每个 rank 的压缩专家权重 | 十进制 GB |
|---|---:|
| 预填充，每层按实际路由去重 | 49.40 |
| 解码，所有正确位置按层去重 | 27.75 |
| 预填充和正确解码位置合并后按层去重 | 56.15 |
| 全部专家 | 98.08 |

前 20 层处理 414 行，其余 20 层处理 238 行。双机记录的每层专家集合、行数和字节数均相同。跨层累计有 7,731 个活跃的“层、专家”组合。其中 5,384 个最多处理 8 行，占 69.6%。表中解码去重使用上轮真实生成序列。56.15 GB 假设同一层的同一权重可以跨所有未来位置只读一次；当前引擎实际执行 13 轮解码，每台逻辑读取 119.15 GB。按上轮实测的约 242 GB/s 扫描速度，分开处理预填充和理想全知解码的 77.15 GB 要约 0.319 秒；相对 0.349 秒的五倍时间预算，只剩约 30 毫秒给其余阶段。这是条件估算，没有进行全知解码实测。[访问统计](../runs/spark-code-009/replay/summary.json) · [解码权重扫描](spark-weight-read.md)

## Down 投影

在同一层、相同激活和路由上复用部署包的核函数。比较原来的 32 行 grouped_rows 与两种 64 行 grouped_mma。后两种的 K 步长分别为 2 和 6，两端的 18-tile K 链都支持。每层按原版、A、B、B、A、原版的顺序测量，相邻层交换 A、B。GPU 事件只计 down 投影，随后运行原有 combine 并逐字对比。每个 rank、每种备选的单次全层比较均覆盖 66,764,800 个 FP32 输出值，重复两遍，两遍均无差异或非有限值。[诊断补丁](../runs/spark-code-009/trace.patch) · [上游 CUDA 启动方式](https://github.com/bertholomus/TensorFold/blob/deepseek-v41-tp2/src/tensorfold/cuda/exl3/experts_grouped.cuh)

| Down 投影，40 层合计 | Head | Worker |
|---|---:|---:|
| 原始 grouped_rows | 94.80 ms | 93.89 ms |
| grouped_mma，KB=2 | 149.36 ms | 148.29 ms |
| grouped_mma，KB=6 | 163.58 ms | 167.59 ms |

两种更宽的内核在相同输入上均更慢。本轮保留原来的 down 投影。此表只衡量投影阶段。[重放结果](../runs/spark-code-009/replay/summary.json) · [双机恢复](../runs/spark-code-009/replay/final-health.json)

## 从 down 的结果生成 gate/up 候选

RSI 使用两端重放结果与路由直方图生成了三处相关的 Zig 修改。模型把已有的 32 行 folded grouped_rows 内核注册到引擎，并针对目标模型尺寸接入 gate/up 的启动路径。候选沿用原来的 down、路由、权重及激活函数，模型的补丁和已晋级父补丁合成后编译。[模型原始补丁](../runs/spark-code-009/proposal/candidate.patch) · [构建清单](../runs/spark-code-009/build/builds.json)

两版通过四道独立功能回归。训练集四次配对的有效吞吐变化为 −1.46%、−7.64%、−4.47% 和 +9.17%，平均 **−1.10%**，扣减两倍标准误为 −8.40%。在 0% 晋级门槛下，框架保留了原来的 gate/up 路径；这份候选没有使用本轮保留的验证集和最终测试集。[配对结果](../runs/spark-code-009/api/train/decision.json) · [回滚核验](../runs/spark-code-009/api/final-health.json)

另在相同训练集和相同设置 `parallel=8, drafts=1, graphs=0` 上，与未修改的 TensorFold 做了四轮配对。含既有合批优化的候选平均快 8.14%。这个结果包含父版本的已有收益；选择 gate/up 路径的依据是与父版本直接相比的 −1.10%。[同参数原始二进制对照](../runs/spark-code-009/direct-train/decision.json)

在相同路由、激活和工作列表上对 gate/up 做逐层交叉重放，原版在两端合计分别用 216.55 和 217.55 毫秒，候选约为 251.89 和 256.72 毫秒。对 414 行的前 20 层，两端没有任何一层因切换而变快；对 238 行的后 20 层，head 有 3 层更快，worker 有 2 层更快。原始和候选的激活输出逐字一致。现有证据不支持仅依据这两种批大小切换内核。[逐层计时分组](../runs/spark-code-009/wide-draft/measure-r1/gate-summary.json)

## 用现有 DSpark 预测更长的草稿

保持目标模型、采样和已提交的输出不变。在同一批请求、相同的 36 个真实草稿起点上，以原版已验证的上下文直接预测 6 或 8 个位置。两个 rank 给出的草稿完全相同，实际返回的仍是原版 token 序列。初试发现部署包缺少六行 posted mix 的默认 tile，以及六行 drafter 路由投影的专用内核。诊断分别改用部署包中的三行 mix tile 和五行、十行路由内核；尾部重算少量重叠行，两次失败均恢复了服务。[逐次预测记录](../runs/spark-code-009/wide-draft/measure/profile.json)

| 36 个原版起点 | 原版按当次请求的深度 | 6 个位置 | 8 个位置 |
|---|---:|---:|---:|
| 正确前缀长度之和 | 141 | 167 | 183 |
| 只计原版当次请求的深度 | 141 | 142 | 140 |
| 连续正确超过 5 个 token 的起点 | 0 | 16 | 17 |
| 第 6 个及以后仍命中的 token 总数 | 0 | 16 | 36 |

8 个位置的方案有 9 次全部命中。16 个实际批次里，6 个位置的额外诊断推理共用约 76.7 毫秒，8 个位置用约 84.2 毫秒。这些起点有重叠，命中数不能直接换算为实际节省的轮数或端到端加速。RSI 因此生成 8 个位置的引擎源码候选，并接入原有目标验证和独立对照流程。[命中统计](../runs/spark-code-009/wide-draft/measure/summary.json) · [模型提案](../runs/spark-code-009/proposal-draft/candidate.patch)

8 位置的真实服务补丁在 TP=2、目标隐层 5120、原生 DSpark 宽度 5、最多 8 条服务流、关闭 graphs 时启用。四流以上的草稿批次分为不超过四流的子批，验证仍由原目标模型完成。两端运行的服务进程均实际发起了 8 步草稿。该服务版本只需要 8 位置的路由分块；6 位置影子诊断专用的 mix 改动未进入候选。[打包补丁](../runs/spark-code-009/draft-service/candidate.patch) · [两端实际调用](../runs/spark-code-009/draft-api/wide-dispatch.json)

对比当前晋级版本，8 位置服务通过四个独立功能回归用例。训练集每版完整生成 624 个 token，内容和指纹相同。四轮配对收益为 +4.77%、−2.79%、+3.62%、+6.69%。平均 **+3.07%**，扣减两倍标准误后 **−1.03%**，未通过晋级门槛。四次中唯一变慢的一次，候选只合并了 3 个请求；其余三次和对照的四次都合并了 4 个。这是同时观察到的分组差异，不能单凭一次差异归因。所有样本都计入晋级判定。[完整配对判定](../runs/spark-code-009/draft-api/train/decision.json) · [入批记录](../runs/spark-code-009/draft-api/dispatch.jsonl) · [恢复核验](../runs/spark-code-009/draft-api/final-health.json)

另做四轮训练集配对，直接比较线上 TensorFold 原版（graphs=1）和包含既有合批改动的 8 位置候选（graphs=0）。每轮固定 4 客户端。两版的平均有效吞吐分别为 2.259 和 2.641 请求/秒。逐轮相对增益为 19.78%、18.58%、9.57%、20.00%，平均 **+16.98%**。每轮 P95 首 token 延迟的均值从 884 降至 743 毫秒。核对全部 32 个回答后，文本、token 指纹、结束原因、用量和缓存计数逐请求一致。此对照衡量组合改动相对线上原版的收益。8 位置改动自身仍以与当前晋级版本的比较为准。本轮保留集未开启。[原版配对结果](../runs/spark-code-009/draft-direct-train/decision.json) · [恢复状态](../runs/spark-code-009/draft-direct-train/final-health.json)
