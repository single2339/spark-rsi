import json,shutil
from pathlib import Path
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
m=read(r/'measurements.json');d=read(r/'decision.json');release=read(r/'release-decision.json');active=release['active']
a,b=(d['scores'][k] for k in 'AB')
phase=m['phases'];candidate_phase=m['EXPERT_FIRST/phases']
doc=Path('docs/spark-single-stream-rsi-004.md')
doc.write_text(f"""# 两台 DGX Spark 上的 solo-003 单请求解码实验

使用 DeepSeek-V4.1-Flash-1017、TP=2 和相同的服务配置。目标为单个中文请求首 token 之后达到 120 token/s。所有 HTTP 请求串行发送，使用贪心解码、关闭思考、自然 EOS、零提示缓存命中。生成速率用所有请求的输出 token 数各减一再求和，除以首末内容事件之间的总时间。端到端速率计入首 token 等待。

## 瓶颈复测

九道开发题各测两遍，基线为 57.45 token/s，共 2482 个输出 token。按客户端时钟折算，每个目标验证轮用 32.79 ms，推进 1.88 个首 token 后的输出 token。保持此轮耗时，达到 120 token/s 需要每轮推进 3.93 个。保持当前推进量，则每轮最多可用 15.70 ms。[开发请求记录](../runs/spark-solo-004/solo-003/screen/result.json)

另外用相同版本的原生双机执行器重放前三道题，逐题核对服务 token 指纹、长度和停止原因。共 228 个验证轮。GPU 时钟给出的目标验证轮区间在两端均约 28.73 ms，其中 MoE 专家区间为 head 14.79 ms、worker 14.68 ms，占各自时钟区间之和的 51.5% 和 51.1%。两个 rank 同时工作。这些区间可能包含等待。计时未区分内存带宽与计算占用。[双机剖析](../runs/spark-solo-004/phases/profile.json) · [指标汇总](../runs/spark-solo-004/measurements.json)

## RSI 逐轮实验

本地提案模型在三个可编译的源码方向中选择，第二、三轮分别读入此前全部开发结果。每个候选都从同一份 solo-003 源码构建，在真实服务中预热和测速。每轮核对完整文本、token 指纹、用量、停止原因，然后恢复两台线上进程。六道独立题在选定候选后首次运行。相关开源实现也使用按命中调整草稿深度的方法，本轮实现保留了本机引擎原有的精确目标验证。[开源双 Spark 实现](https://github.com/raspy135/deepseek-v41-flash-dgx-spark-dual-adaptive/blob/main/docs/decode-dynamic-depth.md)

| 开发集源码版本 | 生成 token/s | 端到端 token/s | 验证轮数 | 草稿接受数 / 验证数 |
|---|---:|---:|---:|---:|
| solo-003 | 57.448 | 54.516 | 1308 | 1172 / 2144 |
| 先预取共享专家权重 | 57.453 | 54.451 | 1308 | 1172 / 2144 |
| 有两个可用草稿时至少验证两个 | 56.603 | 53.716 | 1259 | 1221 / 2673 |
| 连续命中至少两步后尝试五步草稿 | 57.046 | 54.039 | 1304 | 1176 / 2184 |

第一轮将窄验证窗口的 8 MiB L2 预取预算优先用于共享专家的 gate/up 权重。两端日志均确认执行。独立的原生重放中，该补丁的专家计时为 head {candidate_phase['head']['expert_ms']:.2f} ms/轮、worker {candidate_phase['worker']['expert_ms']:.2f} ms/轮。第二轮节省 49 个验证轮，但每轮升至 34.58 ms。第三轮多验证了 40 个草稿，只多接受 4 个。所有开发回答与基线一致。[第一轮提案](../runs/spark-solo-004/round-1.json) · [第二轮反馈](../runs/spark-solo-004/round-2.json) · [第三轮反馈](../runs/spark-solo-004/round-3.json) · [冻结记录](../runs/spark-solo-004/selection.json)

## 独立测试与版本状态

冻结预取补丁后，按旧版、新版、新版、旧版的顺序测试六道新中文题，每次切换后预热。预先规定，若两个配对方向不一致，同一补丁再做一次完整 ABBA 后合并。最终每版有 {a['requests']} 个请求和 {a['tokens']} 个输出 token。逐对生成速度变化分别为 {', '.join(f'{(p-1)*100:+.2f}%' for p in d['pairs'])}。所有独立题均通过文本、指纹、用量、EOS 和零提示缓存核验。[冻结协议](../runs/spark-solo-004/protocol.json) · [独立实测](../runs/spark-solo-004/EXPERT_FIRST/confirm/result.json) · [最终决定](../runs/spark-solo-004/decision.json)

| 六道独立题 | solo-003 | 预取补丁 | 变化 |
|---|---:|---:|---:|
| 生成 token/s | {a['tps']:.3f} | {b['tps']:.3f} | {(b['tps']/a['tps']-1)*100:+.2f}% |
| 端到端 token/s | {a['e2e']:.3f} | {b['e2e']:.3f} | {(b['e2e']/a['e2e']-1)*100:+.2f}% |
| 平均首 token 等待（ms） | {1000*a['mean_ttft_s']:.1f} | {1000*b['mean_ttft_s']:.1f} | {1000*(b['mean_ttft_s']-a['mean_ttft_s']):+.1f} |

""")
if release['deployed']:
 dest=Path('domains/spark/patches/solo-expert-prefetch-first')
 dest.mkdir(exist_ok=True)
 for name in ['increment.patch','candidate.patch','proposal.json']:
    shutil.copyfile(r/d['selected']/name,dest/name)
 shutil.copyfile('domains/spark/patches/solo-neural-depth-three/profile.json',dest/'profile.json')
 prod=read(r/'release/production-test.json')
 msg=f"""按预设的正增益门槛上线 solo-004。复核了两台进程的镜像、二进制和配置。四请求并发回归通过。正式服务串行重跑三道历史题，每题两次，生成 {prod['tps']:.2f} token/s，端到端 {prod['e2e']:.2f} token/s。head 上的 `~/.local/state/spark-rsi/deployments/solo-004/rollback.sh` 可以恢复 solo-003。[发布核验](../runs/spark-solo-004/release/live.json) · [上线复测](../runs/spark-solo-004/release/production-test.json) · [引擎补丁](../domains/spark/patches/solo-expert-prefetch-first/increment.patch)"""
else:
 msg="""本轮保留 solo-003。临时构建已从服务中撤下。已复核两个活动进程、启动配置和健康状态。[恢复核验](../runs/spark-solo-004/final-health.json)"""
with doc.open('a') as f:f.write(msg+'\n')
index=Path('README.spark.md');s=index.read_text()
mark='## TensorFold 引擎模式（当前版本）\n\n'
line=f"本轮以 solo-003 为对照，三项源码实验中，预取补丁的独立题生成速度为 {b['tps']:.2f} token/s，同轮基线为 {a['tps']:.2f} token/s。线上版本为 {active}。[双机瓶颈、逐轮实测与恢复](docs/spark-single-stream-rsi-004.md)\n\n"
if release['deployed']:s=s.replace('当前线上版本为 solo-003。','上一版本为 solo-003。')
if line not in s:index.write_text(s.replace(mark,mark+line,1))
