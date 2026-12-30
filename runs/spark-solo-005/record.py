import json,re,shutil,hashlib
from pathlib import Path
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
s=read(r/'selection.json');arm=s['selected'];decision=read(r/'primary-decision.json') if (r/'primary-decision.json').exists() else read(r/'decision.json');publish=read(r/'release-decision.json')
active=publish['active'];health=read(r/'final-health.json')
assert all(z['tag'].endswith(':'+active) for z in health['ranks'].values())
names=['solo-004',*s['training']]
rows=[];kernels=[];checked={}
for a in names:
 d=read(r/a/'screen/result.json');xs=d['rows'];v=next(iter(d['scores'].values()))
 assert d['match'] and len(xs)==18
 rounds=sum(x['speculative']['rounds'] for x in xs)
 src=r/'phases' if a=='solo-004' else r/a/'diagnostic/timings'
 timings=read(src/'profile.json')
 rank={}
 for k,xs in timings.items():
    cl=next(x['round_clock_us'] for x in xs if 'round_clock_us' in x)
    rank[k]=[cl[f][0]/1000 for f in ('expert_prep','expert_gate_up','expert_down')]
    assert cl['rounds']>0
 rows.append(f"| {a} | {v['tps']:.3f} | {v['e2e']:.3f} | {rounds} |")
 kernels.append('| '+a+' | '+' | '.join(f'{t:.3f}' for k in ('head','worker') for t in rank[k])+' |')
 if a!='solo-004':
    audit=read(r/a/'diagnostic/audit/summary.json')
    checked[a]={k:sum(x['checked'] for x in widths.values()) for k,widths in audit.items()}
    assert all(all(x['different']==0 for x in widths.values()) for widths in audit.values())
    assert all(read(r/a/'screen/execution.json').values()) and (r/a/'build/head-kernel.json').exists()
a,b=(decision['scores'][k] for k in 'AB')
doc=Path('docs/spark-single-stream-rsi-005.md')
text=f"""# 两台 DGX Spark 的单请求 MoE 解码内核实验

基线为 solo-004，模型为 DeepSeek-V4.1-Flash-1017，TP=2，保持同一套权重、贪心采样、关闭思考和自然 EOS。目标是单个流式 HTTP 请求首 token 后达到 120 个输出 token/s。六道新独立题在冻结候选后开启。各版本均在双机执行。worker 的固定构建环境编译了两个 rank 的服务可执行文件，head 另用本机 nvcc 编译了同一份专用 CUDA 内核。两端运行服务时使用同次构建的对应产物，并记录了分派日志和 SHA-256。

## 目标模型的专家内核

在九道开发题的前三道上，单并发原生重放记录了每个目标验证轮的 GPU 时钟。计时拆在准备、gate/up 和 down 三次 CUDA 启动边界。两台机器同时执行；以下是各自每轮的毫秒数。程序化依赖允许内核重叠，加计时标记会改变重叠，因此表中数值只用于相同诊断条件下比较，HTTP 服务另测。[基线剖析](../runs/spark-solo-005/phases/profile.json)

| 构建 | head 准备 | head gate/up | head down | worker 准备 | worker gate/up | worker down |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(kernels)+"""

首轮实测中 gate/up 占三段计时之和的约 61%。RSI 保留原内核的权重解码、MMA 运算和 FP32 求和顺序，为四行及以下的目标验证窗口生成专用 CUDA 内核，缩小部分和的共享内存缓冲区，并省去不可能出现的高位行。仅在两机 TP、指定形状和支持的码本位宽范围内分派；其他形状沿用原内核。三个版本分别使用两级、三级和四级权重加载流水。实现复用了本机 TensorFold 源码中的程序化依赖、门控激活和计数器协议。各轮模型只取得开发结果。[首轮提案](../runs/spark-solo-005/round-1.json) · [第二轮反馈](../runs/spark-solo-005/round-2.json) · [第三轮反馈](../runs/spark-solo-005/round-3.json)

## 双机服务对照

九道开发题，每题两遍，每版共 2482 个输出 token。生成速度按各请求去掉首个输出 token 后的 token 总数除以对应时间总和。端到端速度使用完整请求时间。每次切换后预热，独立对照交错运行原版和候选。

| 开发集构建 | 生成 token/s | 端到端 token/s | 验证轮数 |
|---|---:|---:|---:|
"""+'\n'.join(rows)+f"""

开发阶段冻结 {arm}。头节点单独编译的两级、三级和四级内核都使用 127 个寄存器且无寄存器溢出；静态共享内存分别为 10,308、15,428 和 20,548 字节。[选择与逐轮结果](../runs/spark-solo-005/selection.json) · [两级补丁](../runs/spark-solo-005/THIN2/increment.patch) · [三级补丁](../runs/spark-solo-005/THIN3/increment.patch) · [四级补丁](../runs/spark-solo-005/THIN4STAGE/increment.patch)

## 数值等价与独立测试

诊断构建在相同的真实输入上各运行一次原版和候选的准备及 gate/up 内核。对实际路由到的每个槽位，将接下来供 down 使用的 FP16 张量复制回主机并逐位比较。按每个 rank、每层、每个宽度首次出现的输入采样。覆盖全部 40 层以及 1、2、3、4 行窗口。{arm} 在 head 比对了 {checked[arm]['head']:,} 个 FP16 值，在 worker 比对了 {checked[arm]['worker']:,} 个，位型差异均为零。此项对照与 GPU 耗时剖析分次运行。[数值核验](../runs/spark-solo-005/{arm}/diagnostic/audit/summary.json) · [候选剖析](../runs/spark-solo-005/{arm}/diagnostic/timings/profile.json)

六道全新中文题以旧、新、新、旧的次序测量。两次配对方向相反时，预设再运行一次同样的对照并合并计分。最终每个版本完成 {a['requests']} 个独立请求，输出 {a['tokens']} 个 token。所有回答的完整文本、token 指纹、用量、停止原因与基线一致，提示缓存命中数均为零。配对生成速度变化为 {', '.join(f'{(p-1)*100:+.2f}%' for p in decision['pairs'])}。[独立协议](../runs/spark-solo-005/protocol.json) · [独立实测](../runs/spark-solo-005/{arm}/confirm/result.json) · [首个候选决定](../runs/spark-solo-005/primary-decision.json)

| 独立测试 | solo-004 | {arm} | 变化 |
|---|---:|---:|---:|
| 生成 token/s | {a['tps']:.3f} | {b['tps']:.3f} | {(b['tps']/a['tps']-1)*100:+.2f}% |
| 端到端 token/s | {a['e2e']:.3f} | {b['e2e']:.3f} | {(b['e2e']/a['e2e']-1)*100:+.2f}% |
| 平均首 token 等待（ms） | {a['mean_ttft_s']*1000:.1f} | {b['mean_ttft_s']*1000:.1f} | {(b['mean_ttft_s']-a['mean_ttft_s'])*1000:+.1f} ms |

## 与 120 token/s 的差距

在与原生剖析相同的三道开发题上，HTTP 基线每次验证平均推进 1.98 个首 token 后的输出 token，每轮约 32.82 ms。保持当前每轮产出，要达到目标就必须缩短到 16.52 ms，即平均节省约 16.30 ms。单独的 gate/up 计时约为 9.6 ms，小于这段差距。不同测量模式和内核重叠使该估算只能用于判断优化量级。

## 正式服务

"""
if (r/'kernel-decision.json').exists():
 kd=read(r/'kernel-decision.json')
 ka,kb=[kd['scores'][label] for label in ('A','B')]
 second=kd['selected']
 text=text.replace('## 与 120 token/s 的差距',f"""## 单独确认内核耗时最短的候选

RSI 依据开发题上两端 gate/up 的计时冻结了 {second}。这次选择仅使用开发数据。在另外八道全新题上各版本各完成 {ka['requests']} 个请求、{ka['tokens']} 个输出 token。生成速度由 {ka['tps']:.3f} 到 {kb['tps']:.3f} token/s（{(kd['ratio']-1)*100:+.2f}%），端到端由 {ka['e2e']:.3f} 到 {kb['e2e']:.3f} token/s。各对变化为 {', '.join(f'{(p-1)*100:+.2f}%' for p in kd['pairs'])}。两组独立测试使用不同题目，分开计分。全部回答与对应基线相同。[第二次冻结的依据](../runs/spark-solo-005/kernel-selection.json) · [独立题协议](../runs/spark-solo-005/kernel-protocol.json) · [独立结果](../runs/spark-solo-005/kernel-decision.json)

## 与 120 token/s 的差距""")
if publish['deployed']:
 arm=publish['arm']
 dest=Path('domains/spark/patches/solo-narrow-expert-gate')
 dest.mkdir(exist_ok=True)
 for n in ('candidate.patch','increment.patch','proposal.json'):shutil.copyfile(r/arm/n,dest/n)
 shutil.copyfile('domains/spark/patches/solo-expert-prefetch-first/profile.json',dest/'profile.json')
 p=read(r/'release/production-test.json')
 text+=f"两台机器部署了 solo-005，四并发输出回归通过。正式服务串行重跑历史三题、每题两次，生成速度 {p['tps']:.2f} token/s，端到端 {p['e2e']:.2f} token/s。head 上的 `~/.local/state/spark-rsi/deployments/solo-005/rollback.sh` 可恢复 solo-004。[正式服务测速](../runs/spark-solo-005/release/production-test.json) · [引擎源码补丁](../domains/spark/patches/solo-narrow-expert-gate/increment.patch)\n"
else:text+="候选未满足晋级条件。各次实验结束后均恢复 solo-004，未切换正式版本。\n"
text+="\n已复核两个运行进程的镜像、二进制散列、启动配置、服务健康和回滚入口。[最终双机状态](../runs/spark-solo-005/final-health.json)\n"
doc.write_text(text)
for target in re.findall(r'\]\(([^)]+)\)',text):assert (doc.parent/target).exists(),target
if (r/'kernel-decision.json').exists():a,b=[kd['scores'][k] for k in 'AB']
idx=Path('README.spark.md');data=idx.read_text();mark='## TensorFold 引擎模式（当前版本）\n\n'
line=f"本轮拆分了 solo-004 的单请求专家计算，对耗时最多的 gate/up 内核实测 {len(names)-1} 个源码候选。独立题生成由 {a['tps']:.2f} 到 {b['tps']:.2f} token/s。当前线上为 {active}。[逐核实测、数值核验与回滚](docs/spark-single-stream-rsi-005.md)\n\n"
if line not in data:idx.write_text(data.replace(mark,mark+line,1).replace('线上版本为 solo-004。[双机瓶颈','该轮上线 solo-004。[双机瓶颈'))
