# TensorFold 双机实测：投机解码与 CUDA Graph

2026-12-09，两台 DGX Spark 以 TP=2 运行 TensorFold 1.0.2 和 DeepSeek-V4.1-Flash-1017。两轮实测均保留原配置 `parallel=8, drafts=1, graphs=1`。

| 每轮只关闭一项 | 基线有效吞吐（请求/秒） | 候选有效吞吐（请求/秒） | 两次配对变化 | 平均变化 | 启发式下界 |
|---|---:|---:|---|---:|---:|
| 投机解码 `drafts=0` | 2.258 | 1.389 | −38.43%、−38.57% | −38.50% | −38.64% |
| CUDA Graph `graphs=0` | 2.269 | 2.344 | +2.64%、+3.98% | +3.31% | +1.96% |

有效吞吐只计入答案正确且满足首 token 15 秒、端到端 30 秒限制的请求。每轮先测基线与候选，再交换顺序。每次使用相同的 4 个短任务，先预热，再以并发 4、FIFO 测量。表中的吞吐是两次运行的均值，百分比来自同一轮内的配对比较。框架要求平均配对增益减去两倍标准误后超过 10%。两次重复只支持启发式判断。

本地模型首先从两个单参数候选中选择关闭投机解码。候选的 8 个请求均报告 `drafts=false`，基线的 8 个请求均报告 `drafts=true`。框架记录拒绝原因和配对收益，恢复基线，然后将首轮历史传给模型。此时剩余的单参数候选是关闭 CUDA Graph。第二轮实际运行的 head 和 worker 配置均读回 `graphs=0`。本次没有采集 GPU kernel trace。

32 个正式请求全部答对并满足延迟目标。每组配对的输出文本、输入和输出 token 数、缓存 token 数均相同。两个候选都在进化集止步。框架保留了验证集和最终独立测试集。模型原提案还涉及 p99；这些短批次仅用于判断有效吞吐，不能推断生产尾延迟。

实验结束后，两台机器均已恢复原容器。复查确认容器 ID、镜像 ID 和配置摘要与实验前相同。两端租约均已释放，head 维护标记已清除。服务返回 `ok`，最大批量为 8，检查时活跃连接和排队请求均为 0。

可复核[首轮数据](../runs/spark-engine-dg-001/engine-round-000/train/decision.json)、[第二轮数据](../runs/spark-engine-dg-001/engine-round-001/train/decision.json)、[提案和决策历史](../runs/spark-engine-dg-001/engine-state.json)、[双机参数读回记录](../runs/spark-engine-dg-001/engine-events.jsonl)和[恢复后实查](../runs/spark-engine-dg-001/final-health.json)。
