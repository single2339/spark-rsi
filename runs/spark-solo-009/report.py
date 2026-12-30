import json,shutil
from pathlib import Path
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
d=read(r/'decision.json');release=read(r/'release-decision.json');health=read(r/'final-health.json')
sel=read(r/'selection.json');rank=read(r/'SPLIT/phases-train/metrics.json')['rank_ms'];ns=read(r/'timeline/metrics.json')
base,arm=d['scores']['A'],d['scores']['B'];name=d['selected']
a,b=d['wall']['A'],d['wall']['B'];sa,sb=d['split']['A'],d['split']['B']
active=release['active'];assert all(x['tag'].endswith(':'+active) for x in health['ranks'].values())
if release['deployed']:
    dest=Path('domains/spark/patches/solo-gate-critical-path');dest.mkdir(exist_ok=True)
    for filename in ('candidate.patch','increment.patch','proposal.json'):shutil.copyfile(r/name/filename,dest/filename)
    shutil.copyfile('domains/spark/patches/solo-draft-acceptance/profile.json',dest/'profile.json')
gain=(arm['tps']/base['tps']-1)*100
summary=f"双机单请求验证中，最耗时的内核是 MoE gate/up。独立中文问答解码由 {base['tps']:.2f} 变为 {arm['tps']:.2f} token/s（{gain:+.2f}%）。当前服务为 {active}。"
intro='''# 双 Spark 单请求验证关键路径

'''
parts=[intro+summary+'''

## 基线诊断

两台 GB10 以 TP=2 运行 DeepSeek-V4.1-Flash-1017。服务基线为 solo-006，单请求，贪心解码。九道中文开放开发题测到自然 EOS。按层在主 CUDA 流记录时间，分别统计两个 rank。40 层求和后按验证轮数平均。两列的时间各自独立。汇集耗时包含对端等待。

| 每轮阶段（ms） | 主节点 | 工作节点 |
|---|---:|---:|
''']
groups={
    'MoE gate/up':('expert_gate_up',),
    'MoE down':('expert_down',),
    '路由、专家准备与 MoE 尾段':('m_rt','expert_prep','moe'),
    '注意力输入、查询、索引、核心和输出投影':('a_in','a_q','a_idx','a_core','a_woa','a_x','attn'),
    '注意力输出汇集':('gather_a',),
    '专家输出汇集':('gather_m',),
    '注意力与 FFN 的输入混合':('mix_attn','mix_ffn'),
    '输出头':('head',),
    '嵌入、Engram、收尾与等待':('start','embed','engram','post','wait','tail')
}
assert all(set(v)=={k for keys in groups.values() for k in keys} for v in rank.values())
for label,keys in groups.items():
    h,w=(sum(rank[k][stage] for stage in keys) for k in ('head','worker'))
    parts.append(f"| {label} | {h:.3f} | {w:.3f} |\n")
parts.append(f"| 全部主流区间合计 | {sum(rank['head'].values()):.3f} | {sum(rank['worker'].values()):.3f} |\n")
cal=read(r/'TRACE/wall-train/metrics.json')
parts.append(f"\n关闭逐层标记后，同组九题的目标前向为 {cal['forward_ms']:.3f} ms/轮，完整验证为 {cal['verify_ms']:.3f} ms/轮。逐层时钟会改变调度，上表只用于定位各阶段。\n")
parts.append(f"""
另用生产版 lane 二进制、关闭阶段计时、在两个 rank 同时采集 Nsight Systems CUDA 时间线。两道题各输出前 32 个 token，逐个对照原始输出。共 {ns['head']['rounds']} 个验证窗口，每端有 {ns['head']['gate_launches']:,} 次目标 gate/up 调用。窗口取每轮第一个 gate/up 开始到最后一个 gate/up 结束。区间裁剪排除了起止之外的工作。在每端按时间线扫描，gate/up 单独运行、没有其他 GPU 内核同时活动的时间分别为 {ns['head']['exclusive_kernel_ms']['tf_solo_gate_up']:.2f} 和 {ns['worker']['exclusive_kernel_ms']['tf_solo_gate_up']:.2f} ms/轮，两端均排第一。该指标只排除内核之间的重叠。它不能分离网卡、DMA 或 CPU 并行工作。[分段数据](../runs/spark-solo-009/SPLIT/phases-train/metrics.json) · [时间线统计](../runs/spark-solo-009/timeline/metrics.json)

## RSI 源码实验

RSI 在本地服务上读取上一轮开发测量，从经过源码审查的改动中选择下一项。每项均从 solo-006 出发，两端独立编译各自的实际可执行文件。日志核对了两个 rank 的执行标记。开发集实际请求各跑两次。下表的完整验证耗时取逐轮主机计时，关闭逐层 CUDA 计时。gate/up 一栏来自单独开启 GPU 标记的剖析。

| 版本 | gate/up 主/工作节点（ms） | 完整验证（ms/轮） | 提交 token/轮 | HTTP 解码 token/s |
|---|---:|---:|---:|---:|
""")
for key,h in sel['development'].items():
    parts.append(f"| {key} | {h['gate_ms']['head']:.3f} / {h['gate_ms']['worker']:.3f} | {h['verify_ms']:.3f} | {h['per_round']:.4f} | {h['http_tps']:.3f} |\n")
repeat=read(r/'solo-006/baseline-recheck/result.json')['scores']['A']
parts.append(f"\n首次开发集 HTTP 基线采样与 worker 诊断构建同一时段。全部源码编译结束后，在打开独立集之前，再测同组九题两遍，空闲构建条件下基线为 {repeat['tps']:.3f} token/s。正式晋级使用独立集交替对照。\n")
desc={'REGLOAD':'把打包权重直接加载到 warp 寄存器，移除共享内存环和逐步等待。','VECTORZ':'把 gate/up 尾部每个 split 的四个 FP32 部分和合为一次对齐向量读取。','TILEPAIR':'让同一专家、同一输出 tile 的 gate/up 与 K 分块相邻发射。','L2LINE':'为原有异步权重拷贝增加 128 字节 L2 预取提示。'}
for j in [1,2,3]:
    k=read(r/f'round-{j}.json')['candidate'];parts.append(f"\n第 {j} 轮 {k}。{desc[k]} [RSI 提案](../runs/spark-solo-009/round-{j}.json) · [增量补丁](../runs/spark-solo-009/{k}/increment.patch)\n")
parts.append(f"""
## 冻结候选的独立测试

按开发集 HTTP 解码速度在逐 token 通过的候选中选出 {name}。在运行独立测试之前冻结候选。六道全新的中文题使用 ABBA，对两个配对的增益方向不一致时再做一次 ABBA。

| 指标 | solo-006 | {name} |
|---|---:|---:|
| 完整验证平均耗时 ms/轮 | {a['verify_ms']:.3f} | {b['verify_ms']:.3f} |
| 完整验证 P95 ms/轮 | {a['verify_p95_ms']:.3f} | {b['verify_p95_ms']:.3f} |
| 同步目标前向 ms/轮 | {a['forward_ms']:.3f} | {b['forward_ms']:.3f} |
| 完整解码步骤 ms/轮 | {a['step_ms']:.2f} | {b['step_ms']:.2f} |
| gate/up 主/工作节点 ms/轮 | {sa['rank_ms']['head']['expert_gate_up']:.3f} / {sa['rank_ms']['worker']['expert_gate_up']:.3f} | {sb['rank_ms']['head']['expert_gate_up']:.3f} / {sb['rank_ms']['worker']['expert_gate_up']:.3f} |
| 验证轮数 | {a['rounds']} | {b['rounds']} |
| 实际提交 token（排除每题首 token） | {a['committed']} | {b['committed']} |
| 每轮实际提交 token | {a['per_round']:.4f} | {b['per_round']:.4f} |
| 单请求 HTTP 解码 token/s | {base['tps']:.3f} | {arm['tps']:.3f} |
| 含首 token 等待的 HTTP 端到端 token/s | {base['e2e']:.3f} | {arm['e2e']:.3f} |

验证计时包含双机发送、目标前向、状态吸收和取回结果，完整解码步骤另含草稿等工作。每轮提交数取该轮结束与开始时输出长度的差。HTTP 测速使用首末流式内容块间的时间。独立题两端版本逐个核对了 {a['tokens']} 个 token ID，含自然 EOS。HTTP 核对了文本、token 指纹、用量及停止原因。配对解码速度变化依次为 {', '.join(f'{(v-1)*100:+.2f}%' for v in d['pairs'])}。

以候选实测的提交量计算，120 token/s 要求完整轮次不超过 {b['per_round']*1000/120:.2f} ms。最终按冻结的独立集速度门槛与质量门槛处理，两端 PID 1 哈希、运行镜像、服务健康和回滚脚本均已核验。[独立结论](../runs/spark-solo-009/decision.json) · [逐轮验证记录](../runs/spark-solo-009/{name}/wall-independent/profile.json) · [当前服务](../runs/spark-solo-009/final-health.json)
""")
if release['deployed']:
    score=read(r/'release/production-test.json')
    parts.append(f"\n发布后的历史中文题复测为 {score['tps']:.2f} token/s。历史题使用另一组提示词。[实测记录](../runs/spark-solo-009/release/production-test.json)\n")
doc=Path('docs/spark-single-stream-rsi-009.md');doc.write_text(''.join(parts))
idx=Path('README.spark.md');s=idx.read_text()
if doc.name not in s:
    anchor='## TensorFold 引擎模式（当前版本）\n\n'
    s=s.replace('当前服务版本为 solo-006。[小窗口','该轮保留 solo-006。[小窗口',1)
    idx.write_text(s.replace(anchor,anchor+summary+'[关键路径、逐轮补丁与独立实测](docs/'+doc.name+')\n\n',1))
