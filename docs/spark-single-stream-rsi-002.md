# TensorFold 单请求中文生成，RSI 第二轮

两台 DGX Spark 用 TP=2 运行同一套 DeepSeek-V4.1-Flash-1017 目标权重。本轮以线上 035 的单请求首 token 后速率为对照，两倍指同题、同次测试下速率比达到 2。上一轮独立集的对照为 52.51 token/s，折算目标约 105 token/s。

## 验证器能否支撑两倍

诊断程序逐题对照 035 的 token 指纹，从原版回答还原出完整 token ID。它关闭神经草稿器，把正确的后续 token 作为候选交给原来的目标验证器。每轮最后的输出仍由目标模型生成，EOS 也须由模型预测。三道开发题串行运行。排除预热后，每种宽度每题执行两次，输出全部与 035 逐 token 一致。时间取原生执行器所有验证轮的墙钟耗时，扣除预填充和首 token。

| 每轮最多位置，含当前 token | 验证轮数 | 首 token 后输出数 | 验证耗时 | 正确草稿条件下的生成速度 |
|---:|---:|---:|---:|---:|
| 3 | 304 | 904 | 9.124 s | 99.08 token/s |
| 5 | 184 | 904 | 6.814 s | 132.66 token/s |
| 9 | 104 | 904 | 4.989 s | 181.20 token/s |

这些数值只测目标验证器处理已知正确草稿的速度。真实服务还须生成草稿，并承担预测错误的开销。[诊断协议](../runs/spark-solo-002/oracle/protocol.json) · [逐题执行日志](../runs/spark-solo-002/oracle/head.log) · [汇总数据](../runs/spark-solo-002/oracle/results.json)

## RSI 怎样选择补丁

框架把开发题的接受率、固定草稿深度的回退和验证器的轮耗时交给本地模型。模型从三个可编译方向中优先选择缩短单流草稿块，其次选择校准选宽所用的时间表。审查时修正了两处错误。模型混淆了草稿器和验证器的成本，并提出真实草稿必须 100% 命中的要求。晋级使用输出等价和实测速率。验证器可以拒绝错误草稿。[模型输入](../runs/spark-solo-002/proposer-input.json) · [模型第一轮提案](../runs/spark-solo-002/proposal.json)

首个候选把单流浅层请求的草稿计算从 5 个位置缩为 3 个。两端编译成功，服务在预热时报告缺少适配该形状的 Triton 内核。框架随即恢复 035。另一候选用本轮 3、5、9 位置的平均轮耗时校准单流验证宽度。中间宽度线性插值，1 和 2 位置按前两点外推，只对单个活动请求的神经草稿链启用。独立测试前固定三道新题、流式请求参数和判断条件。[失败记录](../runs/spark-solo-002/SMALL_BLOCK/screen/rejection.json) · [选宽源码](../runs/spark-solo-002/COST_TABLE/increment.patch) · [冻结题集](../runs/spark-solo-002/protocol.json)

修订后的三位置草稿补丁复用已安装的五行路由投影内核，只消费前三行。两端日志均确认执行了该路径。开发题输出逐 token 相同，首 token 后速度由 54.08 增到 54.47 token/s。时间表候选在开发题上达到 54.61 token/s。RSI 将这两份实测发回本地模型。模型选择单独测试目标验证器的 CUDA Graph，保留 035 的草稿器执行路径和深度策略。[三位置修订](../runs/spark-solo-002/SMALL_PADDED/increment.patch) · [选宽实测](../runs/spark-solo-002/COST_TABLE/screen/result.json) · [第二轮模型决定](../runs/spark-solo-002/feedback.json)

单独给目标验证器启用 CUDA Graph 时，两台机器都缓存了三段图。开发题实测 51.24 token/s，低于 035 的 54.08。框架冻结了开发题最快的选宽候选。[双端图记录](../runs/spark-solo-002/TARGET_GRAPH/screen/execution.json) · [开发题排名](../runs/spark-solo-002/selection.json)

## 独立测试

每组使用三道新中文题，同时只发一个请求。按 035、候选、候选、035 的顺序执行，每次切换后预热。各候选使用不同的题组，每个增益都相对于同组 035。三个开发候选的排序在打开第一组新题前冻结。第二组题和启用条件在第一组对照完成前写入文件。所有统计使用非缓存、关闭思考、自然 EOS 的完整流式回答。端到端时间包含首 token 前的等待。

选宽候选在第一组新题的两次配对中分别慢 1.19% 和 0.95%。生成速度由 54.10 降到 53.52 token/s，完整输出全部与 035 一致。[第一组独立对照](../runs/spark-solo-002/decision.json)

第二组新题测试开发题排名第二的三位置草稿候选。035 为 49.90 token/s，候选为 50.11 token/s，增幅 0.40%。两次配对分别为 +0.79% 和 +0.01%。端到端由 47.52 增到 47.72 token/s，平均首 token 等待两版均为 147 ms。每版六个回答、770 个 token，逐题核对完整文本、用量、token 指纹和正常结束原因。相对于这样的小幅差异，两对观测只能支持有限的精度。[第二组测试题](../runs/spark-solo-002/fallback-protocol.json) · [第二组结果](../runs/spark-solo-002/fallback-decision.json)

上轮固定四个草稿时，一轮平均耗时 41.92 ms，实际接受了 26.6% 的草稿。假定轮耗时维持这个水平，要达到 105 token/s，一轮需要推进约 4.40 个 token。若每轮恰有四个草稿，外加目标模型给出的一个 token，平均需要接受约 3.40 个，即约 85%。末轮 EOS 和验证宽度的变化会改变这个估算。[固定宽度实测](../runs/spark-solo-001/round-cost.json)

## 上线与原负载复核

回到上一轮的三道历史验证题，交替测试得到 035 为 52.28 token/s，修订后的三位置补丁为 52.30 token/s（+0.04%）。两次配对分别为 −0.07% 和 +0.15%，这一组的差异很小。按用户允许小幅正收益晋级的条件，solo-002 已部署到两台 Spark。模型、量化和服务配置沿用 035。修订只在一个活跃请求、浅草稿深度和相应的双机引擎路径上启用。[历史题交替对照](../runs/spark-solo-002/SMALL_PADDED/historical/result.json) · [已登记的引擎补丁](../domains/spark/patches/solo-short-draft-block/increment.patch)

正式切换后核验了两台机器的镜像、进程散列、启动脚本、模型列表和健康状态。四个并发回归请求的完整输出均与 035 相同。再通过正式 API 串行测历史三道题，每题两次，得到生成 **52.61 token/s**、端到端 **50.27 token/s**、平均首 token 等待 **137 ms**。这组上线读数与配对实验分开记录。服务端点为 `http://192.168.0.35:18891/v1`。在 head 以 nash 用户执行 `~/.local/state/spark-rsi/deployments/solo-002/rollback.sh` 可恢复 035。[上线核验](../runs/spark-solo-002/release/live.json) · [四并发质量](../runs/spark-solo-002/release/multi-quality.json) · [正式服务单请求读数](../runs/spark-solo-002/release/production-test.json)
