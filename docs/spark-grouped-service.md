# TensorFold 双机多请求预填充

两台 DGX Spark 以 TP=2 运行 DeepSeek-V4.1-Flash-1017。前一轮用真实激活验证了多个请求可以共享一次已路由的专家计算。本轮把同一份专家计算补丁接入 TensorFold 原生驱动和服务入口。RSI 模型提出了专家计算补丁。本轮由 Codex 编写批处理调度、rank 间协议和请求状态管理。[原提案和重放数据](spark-packed-prefill.md) · [完整服务补丁](../domains/spark/patches/grouped-prefill/candidate.patch)

## 请求如何执行

服务从现有 FIFO 队列取最多四个就绪请求。只有短文本且输入合计 64 至 512 行时才尝试合并。有可恢复前缀时走原路径。服务不会额外等待凑批。每个请求保有自己的 KV 位置、路由、残差和草稿状态。每层先逐请求执行注意力和路由，再按总行数执行专家计算，最后拆回专家输出，供下一层使用。长提示仍在模型中点按窗口裁剪。原有解码器使用这些结果生成首个 token 和后续回答。

原生驱动在两端都记录了实际合并调用。第一组共 414 个输入 token，四个请求生成了 156 个 token。第二组共 353 个输入 token，另外四个请求生成了 65 个 token。八个完整回答的输出 token 数、停止原因和 token 指纹均与原版服务记录一致。两组原生运行打开了剖面，只用于功能核验。[第一组](../runs/spark-code-005/train/quality.json) · [第二组](../runs/spark-code-005/transfer/quality.json)

## 重建与比较

从仓库根目录运行。构建入口核对八个源文件的 SHA-256，并核对完整补丁的 SHA-256。新建构建目录与生产源码分开。每次运行使用新的输出目录。

```sh
py=.venv/bin/python
$py -m spark_rsi.engine_code build \
  --proposal domains/spark/patches/grouped-prefill \
  --out runs/grouped-service-rebuild
$py -m spark_rsi.engine_code compare \
  --builds runs/grouped-service-rebuild/builds.json \
  --tasks runs/spark-code-005/workloads.json \
  --profile runs/spark-engine-graphs-zero-002/recommended-engine-profile.json \
  --repeats 4 --out runs/grouped-service-recheck
```

比较使用相同的引擎设置与客户端并发。每版先运行独立功能回归，逐项比较回答文本、输出 token 数和指纹。完整请求按 AB、BA、AB、BA 顺序测量。进化集、验证集、最终测试集依次判定。任一阶段失败即恢复原容器。复现历史实验可使用相同任务，后续搜索需重新留出独立测试数据。

## API 对照结果

同一模型运行于 TP=2，引擎使用 `parallel=8, drafts=1, graphs=0`，客户端固定 FIFO、并发 4。原版与候选各跑四次，每轮完整生成至自然结束。表中吞吐是各版本四轮的均值，增益取四个配对比值的均值。

| 数据集 | 原版有效请求/秒 | 候选有效请求/秒 | 配对增益 | 每版输出 token 合计 |
|---|---:|---:|---:|---:|
| 进化集 | 2.337 | 2.468 | +5.61% | 624 |
| 验证集 | 3.827 | 4.125 | +7.77% | 252 |
| 最终测试集 | 3.541 | 3.856 | +8.89% | 288 |

最后一组的四次配对增益分别为 +11.44%、+11.54%、+11.71%、+0.89%。两倍标准误启发式下界为 +3.56%。平均输出吞吐从 63.74 到 69.40 token/s，各轮 P95 首 token 延迟的均值从 709 到 614 ms。每个集合有四种短文本任务。四个额外功能用例通过。全部 48 对计时请求的文本、结束原因、输入和输出 token 数、缓存 token 数、输出 token 指纹逐项相同。[逐阶段汇总](../runs/spark-code-005/api-r3/summary.json) · [晋级决策](../runs/spark-code-005/api-r3/decision.json)

第一次功能基线运行中，一道库存题要求返回数组，原版返回了包含标签的对象数组。实验退出并恢复。修订方案明确指定数字格式，两版使用同一批任务。另一次集成测试发现 CUDA 适配层漏传批处理回调，两端均未进入合并路径，框架恢复了服务。补齐适配层后重新编译并从头比较。当前比较入口在候选每次测量前后采集两端的新调用记录。两端都须记录同一批次。独立测试包含全部四次配对。[调用记录](../runs/spark-code-005/api-r3/dispatch.jsonl) · [双机恢复核验](../runs/spark-code-005/api-r3/final-health.json)

## 与线上原始配置直接比较

用同一最终测试集另做四次配对。对照为原版二进制和线上原始配置 `graphs=1`，候选为新版二进制和 `graphs=0`。两边都使用 `parallel=8, drafts=1` 和客户端并发 4。有效吞吐从 3.417 增至 3.878 请求/秒，配对增益 **+13.50%（1.135×）**。输出吞吐从 61.51 增至 69.80 token/s。平均每轮 P95 首 token 延迟从 675 降到 621 ms，P95 完成延迟从 1.170 降到 1.031 秒。每版均生成 288 个 token，四次配对的增益范围为 +10.29% 到 +16.81%。这组数据直接测量参数和源码的合计效果。[直接对照](../runs/spark-code-005/production/summary.json) · [最后恢复核验](../runs/spark-code-005/production/final-health.json)
