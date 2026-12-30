# DGX Spark 环境检查

检查日期：2026-12-09（Asia/Shanghai）。设备使用 UTC 显示系统时间。
连接通过已有 SSH 密钥完成，无密码写入文件。

| 项目 | Head | Worker |
|---|---|---|
| 主机 | spark-8a95.local | spark-a0d6.local |
| 管理网地址 | 192.168.0.35 | 192.168.0.34 |
| SSH 用户 | nash | nash |
| 系统 | Ubuntu 24.04.4 / aarch64 | 相同 |
| GPU | GB10 | GB10 |
| 驱动 | 580.173.02 | 相同 |
| nvidia-smi CUDA 显示 | 13.0 | 相同 |
| 系统内存 | 121 GiB | 121 GiB |
| 初次可用内存 | 约 4.8 GiB | 约 6.4 GiB |
| Swap | 无 | 15 GiB，其中约 933 MiB 已用 |
| 磁盘余量 | 约 1.9 TiB | 约 2.0 TiB |
| 管理网协商速度 | 2.5 Gb/s | 2.5 Gb/s |
| RoCE rail 1 | 192.168.100.10 | 192.168.100.20 |
| RoCE rail 2 | 192.168.101.10 | 192.168.101.20 |

内存是统一内存，`nvidia-smi` 的 Memory-Usage 显示 Not Supported。
不能把它解读为没有占用。使用系统 MemAvailable 和引擎 health 中的 memory 数据联合观察。

## 互连

两端 `rocep1s0f0`、`roceP2p1s0f0` 都为 ACTIVE / LINK_UP。
对应网卡报告 200000 Mb/s，IP MTU 为 1500，verbs active MTU 为 1024。
这是两条 RoCE rail；不据此推断有两条独立 200Gb/s 物理链路。

三次 ping：第一条平均 0.512 ms，第二条平均 0.254 ms，均无丢包。

短时 RDMA write：head -> worker，CPU 内存，64 KiB，QP=1，GID index=3，duration=3 秒。

| 通道 | 平均实测 |
|---|---|
| rocep1s0f0 | 97.41 Gb/s |
| roceP2p1s0f0 | 95.68 Gb/s |

两项分别测试，不能相加宣称聚合吞吐。不代表 GPU direct 或模型 collectives 的性能。
没有修改 MTU、时钟、驱动、路由或网卡配置。

## 当前模型与引擎

- API：`http://192.168.0.35:18891`。
- API model：`DeepSeek-V4.1-Flash-1017`。
- 引擎：`tensorfold-native 1.0.2`，原生 Zig，TP=2。
- 已部署量化目录标识：`DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`。
- 容器名称：两端均为 `dsv41-1017-exl3-tf`。
- 镜像标签相同，但 head/worker 的镜像 ID 不同。应分别记录，不按标签认定二进制相同。
- head 镜像 ID：`sha256:d33f9f65dbecb7055d797b0f75ed508409be8044e2823da38042c79c718b40ce`。
- worker 镜像 ID：`sha256:d8f4d2e295de492a9b0ddcd21ba5f93eff74a1ec8ceffb338f68e3f4f27c7a6b`。
- Head 参数：context 1048576、parallel 8、max-tokens 32768、默认 thinking 开启。
- Worker 参数：streams 8、drafts/graphs/side/prefetch/aio 均为 1、使用两条 RoCE rail。
- health 初始显示模型 active memory 约 113.44 GB（十进制）。
- 模型文件、Engram 和 rank cache 已存在。没有下载新权重。
- 8001 端口是 model-registry，不是推理接口。

## 已验证与待验证

1. SSH、设备状态、两条 RoCE 通道和模型 health 已验证。
2. 真实非流式请求返回 `SPARK_OK`。API 返回 4 completion tokens。
3. 实测发现单独 `thinking=false` 没有关闭流式请求的思考；应设置 `chat_template_kwargs.thinking=false`。
4. 服务后来出现持续本机请求，GPU 利用率约 92%。框架空闲检查拒绝启动基线，未停止这些请求。
5. 服务空闲后完成真实流式 smoke、两轮进化与一次最终留出测试，共 72 个计时请求。20 项本地测试通过。
6. 最终留出增益约 6.6%，未过 10% 门槛，已回退客户端策略。详见 `spark-first-run.md`。
7. 结束时模型 health 正常，connections=0、waiting=0，原有引擎参数保持不变。

原始盘点在 `runs/spark-discovery/inventory.json`，第二条 RDMA 原始输出在同目录 `rdma-rail2.json`。
