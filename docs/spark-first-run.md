# Spark RSI 首次运行结果

日期：2026-12-09（Asia/Shanghai）。原始记录位于 `runs/spark-evolve-001/`。

## 结论

框架已在真实 TensorFold / DeepSeek-V4.1-Flash-1017 双机服务上完成提案、重复对照、验证、独立测试和回退闭环。
首个候选在进化集和验证集上有效，但最终留出测试未达到 10% 最小收益门槛，因此没有发布新策略。
已经执行 rollback，`best_policy.json` 恢复为并发 1 / FIFO。两台机器原有服务未重启、未改启动参数。

## 数字

下面比较客户端并发 1 / FIFO 与并发 2 / FIFO。每组 3 次重复。
Goodput 单位为：满足示例 SLO 且答案正确的请求数/秒。
相对增益是逐对比值的平均值，不是两列均值的直接比值。

| 数据划分 | 基线 goodput | 候选 goodput | 平均配对增益 | 筛选 |
|---|---:|---:|---:|---|
| 进化集 | 0.973 | 1.341 | 37.8% | 通过 |
| 验证集 | 0.919 | 1.245 | 35.5% | 通过 |
| 最终留出集 | 1.383 | 1.474 | 6.6% | 不通过 |

- 第二轮候选：并发 2 / shortest_first；进化集平均增益 -0.81%，拒绝。
- 最终留出增益保守启发式下界：5.86%，未过 10% 门槛。
- 共 72 个计时请求；所有计时请求均通过答案检查与示例 SLO。
- 各组另有相同数量的预热请求，不纳入计时分母。
- 计时阶段监控到的最低 MemAvailable：4.81 GiB，高于 3.5 GiB 下限。
- 本地测试：20 passed，包含官方核心测试和新增筛选、协议、恢复、回退测试。

## 适用边界

这些是短合成任务、暖缓存、固定有限批次，不能代表长上下文或生产请求率下的收益。
并发 1 是本次客户端实验的基线，不表示已有引擎只能并发 1；引擎原有 parallel=8。
本次优化改变客户端调度，不是 kernel、量化或双机引擎参数提速。
此次留出集已使用，后续不能继续围绕它调参后再把它称作未见测试集。
需要新的生产代表性任务和 SLO，再开始下一次实验。

## 原始证据

- `runs/spark-discovery/inventory.json`：双机盘点。
- `runs/spark-smoke/smoke.json`：真实流式接口验证。
- `runs/spark-evolve-001/environment.json`：实验环境快照。
- `runs/spark-evolve-001/round-000/result.json`：第一轮提案与接受依据。
- `runs/spark-evolve-001/round-001/result.json`：第二轮提案与拒绝依据。
- `runs/spark-evolve-001/audit/decision.json`：最终测试结果。
- `runs/spark-evolve-001/state.json`：完整历史和回退时间。

运行方式见 `README.spark.md`。
