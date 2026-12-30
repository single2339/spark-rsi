# TensorFold 双机解码剖面与第二轮源码实验

2026-12-09，两台 DGX Spark 以 TP=2 运行 DeepSeek-V4.1-Flash-1017。原版和补丁都使用 `parallel=8, drafts=1, graphs=0`，客户端固定为并发 4、FIFO。

## 解码时间花在哪里

在原有 MoE 阶段内加入三个 GPU 时钟标记。两端运行同一份剖面程序。四个请求共生成 156 个 token，经历 13 个解码轮次。全部输出 token 指纹与无剖面的原版服务一致。下表是每轮跨 40 层的平均值，两端并行运行。[插桩补丁](../runs/spark-code-002/instrument.patch) · [双机原始剖面](../runs/spark-code-002/phases/profile.json)

| 每轮 GPU 时钟 | Head | Worker |
|---|---:|---:|
| 专家准备 | 0.60 ms | 0.60 ms |
| Gate/up 投影 | 27.40 ms | 27.29 ms |
| Down 投影 | 14.94 ms | 15.02 ms |
| 全部已计时段 | 63.61 ms | 63.63 ms |

Gate/up 约占 head 已计时段的 43%。插桩会影响相邻内核的重叠。如果其余时段耗时固定，把 gate/up 耗时降到零，按该剖面推算，每轮最多约快 1.76 倍。这个估算描述单轮解码，服务吞吐还取决于每轮产出的 token 数、预填充和调度。

## 补丁和对照

根据剖面和上轮结果，审查者指出每行最后一个槽位都指向同一个共享专家。RSI 模型在审查反馈后生成一行修改。对 385 个专家、7 个槽位的目标解码形状，`r` 行最多选出 `6r+1` 个不同专家。补丁用此上界收紧 gate/up 和 down 的网格。路由、算术、准备阶段的共享内存大小和其他形状沿用原逻辑。[实测补丁](../runs/spark-code-002/proposal-r2/candidate.patch) · [构建清单](../runs/spark-code-002/build/builds.json)

测量关闭全部剖面标记。两端运行前均核对实际进程的二进制 SHA-256。原版和补丁各通过 3 个独立功能回归用例，每个用例的文本、输出 token 数和指纹相同。进化集按 AB、BA、AB、BA 顺序运行，各版本 16 个计时请求全部答对并满足延迟目标。在相同输入、输出和缓存 token 数下，两版各生成 624 个 token。[实验方案](../runs/spark-code-002/experiment/protocol.json)

| 进化集指标 | 原版 | 补丁 |
|---|---:|---:|
| 有效吞吐，请求/秒 | 2.335 | 2.344 |
| 输出吞吐，token/秒 | 91.07 | 91.40 |

四次配对有效吞吐变化为 +0.34%、+1.84%、+0.54%、−1.26%。平均 +0.36%，减去两倍标准误后的启发式下界为 −0.91%。晋级门槛为 0%。框架拒绝候选，验证集和最终独立性能测试集均未启用。两台机器已恢复线上原容器及其二进制，配置回到 `parallel=8, drafts=1, graphs=1`，API 健康，两端租约已释放。[晋级判定](../runs/spark-code-002/experiment/train/decision.json) · [恢复核验](../runs/spark-code-002/experiment/final-health.json)
