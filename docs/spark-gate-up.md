# 双机 TensorFold 的 gate/up 源码实验

2026-12-09，DeepSeek-V4.1-Flash-1017 在两台 DGX Spark 上以 TP=2 运行。基线是已经晋级的合并预填充版本。两版使用相同的 `parallel=8, drafts=1, graphs=0`、FIFO、客户端并发 4、输入和自然结束条件。

## 两端的热点

在训练集的四批真实 API 请求中，两端各记录了 6 组合并预填充，大小为 82 至 388 行。每组分别记录 40 层、准备阶段和输出阶段。下表按各组累计时长计算占比。两端同时执行，不能相加。CUDA 事件区间可含等待时间，不是 DRAM 硬件计数器。[逐组计时](../runs/spark-code-007/measure/groups.json)

| 合并预填充阶段 | Head | Worker |
|---|---:|---:|
| MoE gate/up | 37.3% | 37.9% |
| 注意力 | 18.1% | 18.1% |
| MoE down | 16.1% | 16.0% |
| 两次跨机 gather 合计 | 7.8% | 7.2% |

解码有单独的剖面。对 4 个请求、156 个输出 token 和 13 个解码轮次，gate/up 在 head 和 worker 每轮分别用了 27.40 和 27.29 ms。解码和预填充走不同的内核。[解码剖面](spark-code-shared-expert.md)

## 源码提案、审核和实测

RSI 读取两端的预填充计时。本轮提供了已安装的内核 ABI 和 KB=2 候选方向。模型修改 TensorFold 的 Zig 加载器，对每个量化范围优先选 KB=2，缺失时仍可选 KB=4。第一稿误用量化范围作数组下标。审查后，模型给出第二稿，使用 TensorFold 的三槽映射。第二稿经过隔离编译。两端运行前都核对了进程的二进制散列。[模型补丁](../runs/spark-code-007/proposal-r2/candidate.patch) · [构建清单](../runs/spark-code-007/build/builds.json)

编译产物显示每块静态共享内存从 45,312 字节降至 24,832 字节。端到端测试仍然变慢。两个版本在 4 个独立功能用例上给出相同的完整回答、token 数和指纹。四轮完整输出的进化集对照，每版均生成 624 个 token。已晋级版本和候选平均有效吞吐分别为 2.430 和 2.293 请求/秒。候选的配对变化分别为 −3.51%、−6.87%、−2.26%、−9.79%，平均 **−5.61%**。框架拒绝晋级，保留验证集和最终测试集。服务已恢复。[内核资源](../runs/spark-code-007/gate-resources.txt) · [配对结果](../runs/spark-code-007/api/train/decision.json) · [回滚核验](../runs/spark-code-007/api/final-health.json)

源码实验的 `compare --parent-builds` 可以使用已晋级的构建作对照。省略该选项时对照仍为原始二进制。模型提案只读取训练计时和审查反馈。

## 同参数原版对照

另做四轮 AB/BA 交替测量，使用相同训练任务和引擎设置。未修改的 TensorFold 平均为 2.339 请求/秒，含合并预填充和 KB=2 的候选为 2.342 请求/秒。配对平均变化 +0.15%，减去两倍标准误后为 −1.29%。两组对照的全部完整回答、token 指纹、输出长度、停止原因和缓存 token 数均一致。原版与候选的一次实验不能单独归因 KB=2 的效果，KB=2 的增量效果由上一版对照给出。[原版对照](../runs/spark-code-007/direct-train/decision.json) · [最终恢复核验](../runs/spark-code-007/direct-train/final-health.json)
