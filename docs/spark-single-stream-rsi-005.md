# 两台 DGX Spark 的单请求 MoE 解码内核实验

基线为 solo-004，模型为 DeepSeek-V4.1-Flash-1017，TP=2，保持同一套权重、贪心采样、关闭思考和自然 EOS。目标是单个流式 HTTP 请求首 token 后达到 120 个输出 token/s。六道新独立题在冻结候选后开启。各版本均在双机执行。worker 的固定构建环境编译了两个 rank 的服务可执行文件，head 另用本机 nvcc 编译了同一份专用 CUDA 内核。两端运行服务时使用同次构建的对应产物，并记录了分派日志和 SHA-256。

## 目标模型的专家内核

在九道开发题的前三道上，单并发原生重放记录了每个目标验证轮的 GPU 时钟。计时拆在准备、gate/up 和 down 三次 CUDA 启动边界。两台机器同时执行；以下是各自每轮的毫秒数。程序化依赖允许内核重叠，加计时标记会改变重叠，因此表中数值只用于相同诊断条件下比较，HTTP 服务另测。[基线剖析](../runs/spark-solo-005/phases/profile.json)

| 构建 | head 准备 | head gate/up | head down | worker 准备 | worker gate/up | worker down |
|---|---:|---:|---:|---:|---:|---:|
| solo-004 | 0.392 | 9.616 | 5.777 | 0.395 | 9.584 | 5.750 |
| THIN3 | 0.398 | 9.566 | 5.753 | 0.394 | 9.546 | 5.756 |
| THIN2 | 0.391 | 9.490 | 5.761 | 0.397 | 9.432 | 5.740 |
| THIN4STAGE | 0.396 | 9.571 | 5.763 | 0.400 | 9.588 | 5.760 |

首轮实测中 gate/up 占三段计时之和的约 61%。RSI 保留原内核的权重解码、MMA 运算和 FP32 求和顺序，为四行及以下的目标验证窗口生成专用 CUDA 内核，缩小部分和的共享内存缓冲区，并省去不可能出现的高位行。仅在两机 TP、指定形状和支持的码本位宽范围内分派；其他形状沿用原内核。三个版本分别使用两级、三级和四级权重加载流水。实现复用了本机 TensorFold 源码中的程序化依赖、门控激活和计数器协议。各轮模型只取得开发结果。[首轮提案](../runs/spark-solo-005/round-1.json) · [第二轮反馈](../runs/spark-solo-005/round-2.json) · [第三轮反馈](../runs/spark-solo-005/round-3.json)

## 双机服务对照

九道开发题，每题两遍，每版共 2482 个输出 token。生成速度按各请求去掉首个输出 token 后的 token 总数除以对应时间总和。端到端速度使用完整请求时间。每次切换后预热，独立对照交错运行原版和候选。

| 开发集构建 | 生成 token/s | 端到端 token/s | 验证轮数 |
|---|---:|---:|---:|
| solo-004 | 57.596 | 54.585 | 1308 |
| THIN3 | 57.758 | 54.699 | 1308 |
| THIN2 | 57.652 | 54.603 | 1308 |
| THIN4STAGE | 57.688 | 54.650 | 1308 |

开发阶段冻结 THIN3。头节点单独编译的两级、三级和四级内核都使用 127 个寄存器且无寄存器溢出；静态共享内存分别为 10,308、15,428 和 20,548 字节。[选择与逐轮结果](../runs/spark-solo-005/selection.json) · [两级补丁](../runs/spark-solo-005/THIN2/increment.patch) · [三级补丁](../runs/spark-solo-005/THIN3/increment.patch) · [四级补丁](../runs/spark-solo-005/THIN4STAGE/increment.patch)

## 数值等价与独立测试

诊断构建在相同的真实输入上各运行一次原版和候选的准备及 gate/up 内核。对实际路由到的每个槽位，将接下来供 down 使用的 FP16 张量复制回主机并逐位比较。按每个 rank、每层、每个宽度首次出现的输入采样。覆盖全部 40 层以及 1、2、3、4 行窗口。THIN3 在 head 比对了 3,225,600 个 FP16 值，在 worker 比对了 3,225,600 个，位型差异均为零。此项对照与 GPU 耗时剖析分次运行。[数值核验](../runs/spark-solo-005/THIN3/diagnostic/audit/summary.json) · [候选剖析](../runs/spark-solo-005/THIN3/diagnostic/timings/profile.json)

六道全新中文题以旧、新、新、旧的次序测量。两次配对方向相反时，预设再运行一次同样的对照并合并计分。最终每个版本完成 12 个独立请求，输出 1818 个 token。所有回答的完整文本、token 指纹、用量、停止原因与基线一致，提示缓存命中数均为零。配对生成速度变化为 -0.10%, -0.40%。[独立协议](../runs/spark-solo-005/protocol.json) · [独立实测](../runs/spark-solo-005/THIN3/confirm/result.json) · [首个候选决定](../runs/spark-solo-005/primary-decision.json)

| 独立测试 | solo-004 | THIN3 | 变化 |
|---|---:|---:|---:|
| 生成 token/s | 58.007 | 57.862 | -0.25% |
| 端到端 token/s | 55.420 | 55.318 | -0.18% |
| 平均首 token 等待（ms） | 137.5 | 136.7 | -0.8 ms |

## 单独确认内核耗时最短的候选

RSI 依据开发题上两端 gate/up 的计时冻结了 THIN2。这次选择仅使用开发数据。在另外八道全新题上各版本各完成 16 个请求、2348 个输出 token。生成速度由 55.759 到 56.000 token/s（+0.43%），端到端由 53.153 到 53.396 token/s。各对变化为 +0.49%, +0.37%。两组独立测试使用不同题目，分开计分。全部回答与对应基线相同。[第二次冻结的依据](../runs/spark-solo-005/kernel-selection.json) · [独立题协议](../runs/spark-solo-005/kernel-protocol.json) · [独立结果](../runs/spark-solo-005/kernel-decision.json)

## 与 120 token/s 的差距

在与原生剖析相同的三道开发题上，HTTP 基线每次验证平均推进 1.98 个首 token 后的输出 token，每轮约 32.82 ms。保持当前每轮产出，要达到目标就必须缩短到 16.52 ms，即平均节省约 16.30 ms。单独的 gate/up 计时约为 9.6 ms，小于这段差距。不同测量模式和内核重叠使该估算只能用于判断优化量级。

## 正式服务

两台机器部署了 solo-005，四并发输出回归通过。正式服务串行重跑历史三题、每题两次，生成速度 57.74 token/s，端到端 54.93 token/s。head 上的 `~/.local/state/spark-rsi/deployments/solo-005/rollback.sh` 可恢复 solo-004。[正式服务测速](../runs/spark-solo-005/release/production-test.json) · [引擎源码补丁](../domains/spark/patches/solo-narrow-expert-gate/increment.patch)

已复核两个运行进程的镜像、二进制散列、启动配置、服务健康和回滚入口。[最终双机状态](../runs/spark-solo-005/final-health.json)
