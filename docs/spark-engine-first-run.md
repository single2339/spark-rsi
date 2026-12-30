# 首次 TensorFold 引擎参数实验

日期：2026-12-09，Asia/Shanghai。

## 完成内容

本次真正改变了两台 Spark 上 TensorFold 的引擎配置，重新创建容器并加载模型。
客户端固定并发 4 / FIFO，没有通过调整客户端请求数获得收益。

已接入三项参数：parallel（4/8）、drafts（0/1）、graphs（0/1）。
本次实测覆盖 parallel 8 → 4；另外两项完成双机映射与控制器测试，尚未做真实性能对照。
模型、量化、上下文上限、思考模式、采样设置、请求内容和评分器保持固定。

## 真实验证

1. `runs/spark-engine-check-001`：用相同引擎参数重载两端，真实推理 smoke 通过，再恢复原容器。
2. `runs/spark-engine-evolve-001`：自动巡检占锁，快照阶段退出，没有改变引擎。
3. `runs/spark-engine-evolve-002`：现有 DeepSeek 模型提出 parallel=4 候选，执行 AB/BA 两组对照。

API 在基线报告 `max_batch_size=8`，在候选报告 `max_batch_size=4`，证实实际引擎容量改变。
两端启动参数由同一候选同步生成，按节点保留各自镜像 ID、挂载和其他配置。

| 指标 | 原配置 parallel=8 | 候选 parallel=4 |
|---|---:|---:|
| 平均 goodput（正确且满足示例 SLO 的请求/秒） | 2.250 | 2.287 |
| 平均批次耗时（秒） | 1.778 | 1.749 |
| 答案通过率 | 100% | 100% |
| 示例 SLO 通过率 | 100% | 100% |

两次配对增益为 1.56%、1.76%，平均 **1.66%**。
保守启发式下界约 1.45%，未超过预设的 10% 门槛，候选被拒绝。
输出内容、输入/输出 token 数和缓存 token 数在比较中一致。

由于进化集已拒绝该候选，未执行验证集和最终独立测试，不消耗这些测试数据。
这不构成生产性能提升的证据。任务仍是短合成任务、暖缓存、有限批次。

## 回滚结果

实验结束后恢复原配置 `parallel=8, drafts=1, graphs=1`。
控制器核验原容器 ID 和 Config/HostConfig 摘要一致。

- Head 原容器：`3937728ceaf979cb3b75c8b3b593485d040ca32d00c5110571f2a7f46c8bd97e`。
- Worker 原容器：`ab65401acdc8a3834b319ea1a55b2e37b4f04cc003bbfd37709c5d430d9524f8`。
- 两端 Running，API status=ok，max_batch_size=8，connections=0，waiting=0。
- 两端事务租约已释放，自动巡检的维护标记已清理。
- 未修改生产启动脚本、模型文件、网卡或驱动。

完整证据：

- `runs/spark-engine-check-001/engine-transaction.json`
- `runs/spark-engine-check-001/engine-smoke.json`
- `runs/spark-engine-evolve-002/engine-round-000/proposal.json`
- `runs/spark-engine-evolve-002/engine-round-000/train/`
- `runs/spark-engine-evolve-002/engine-state.json`
- `runs/spark-engine-evolve-002/engine-transaction.json`
- `runs/spark-engine-evolve-002/final-health.json`

## 测试与恢复边界

本地 **58 项测试通过**，包括：严格参数白名单、head/worker 参数同步、节点独立镜像、质量和缓存验证、独立测试隔离、失败后恢复、原容器身份验证、锁冲突、快照响应丢失、部署锁断连、部分租约释放后的无重启恢复。

真实设备验证了重载、参数生效、候选拒绝及原容器恢复。故障注入覆盖由模拟测试验证，未人为破坏线上引擎来触发启动失败。
后续加固了快照重试、部分释放恢复及动作日志；这些恢复分支通过测试，未重新制造真实断网。
SIGKILL、控制电脑断电和长时间断网仍需要 `engine-restore`；不能保证离线时自动恢复。

运行与恢复命令见 [引擎模式说明](spark-engine.md)。
