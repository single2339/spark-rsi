import json,re,shutil
from pathlib import Path
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
d=read(r/'decision.json');sel=read(r/'selection.json');release=read(r/'release-decision.json')
active=release['active'];arm=d['selected'];a,b=[d['scores'][k] for k in 'AB'];ah,bh=[d['first'][k] for k in 'AB']
health=read(r/'final-health.json');assert all(x['tag'].endswith(':'+active) for x in health['ranks'].values())
t=read(r/'target-audit/target-summary.json')
diag=read(r/'shadow/metrics.json');dist=diag['rank'];den=diag['proposed'];wrong=den-diag['proposed_hit']
text=f"""# TensorFold 首位草稿预测实验

两台 DGX Spark 以 TP=2 运行 DeepSeek-V4.1-Flash-1017。基线为 solo-006。每个请求串行执行，使用贪心解码，自然结束。服务测速排除首 token，并另报端到端速度。确认首位命中时逐轮比对真实目标续写，分母为已送验且有目标续写的首位草稿。若引擎采用历史续写，按实际送验的 token 计分。

同类公开实现可参见 [DFlash](https://github.com/z-lab/dflash)。本报告的数据来自本地 TensorFold。

## 同前缀诊断

九题重放共得到 {den} 个首位预测。对两张 GPU 的词表分片各取前八名，再按草稿原始打分合并。每个位置重建的第一名均等于引擎实际首选。{wrong} 次预测错误中，目标 token 排在第二名 {dist['2']} 次，在第三至第八名 {sum(dist[str(i)] for i in range(3,9))} 次，在前八名之外 {dist['9']} 次。第一、二名分差小于 0.5 的 105 个位置错了 67 次。在分差至少为 2 的 330 个位置仍错了 73 次。

在可控制草稿块的 620 个相同前缀上，原版猜对 370 次。移除最近一个已验证位置后仅猜对 237 次。将可见块缩至两行猜对 360 次，增至五行猜对 366 次。这些干预证明近期上下文会改变结果。它们无法为全部错误给出唯一成因。额外插桩改变了部分窗口选择，所以这些回放的时钟不进入速度比较。正式首位命中率采用轻量追踪单独测量。[分数与反事实](../runs/spark-solo-007/shadow/metrics.json) · [草稿打分接近时的提示回放](../runs/spark-solo-007/hint-replay.json)

从目标模型一侧单独检查了 {t['submitted']} 个已送验首位。{t['wrong']} 次失配里，草稿 token 是目标第二名的有 {t['target_rank2']} 次，未进入目标前八的有 {t['target_outside8']} 次。目标前两名分差小于 0.5 的有 {t['target_gap_below_half']} 次，至少为 2 的有 {t['target_gap_at_least_two']} 次。目标对自己第一名与错误草稿的分差中位数为 {t['median_target_penalty']:.2f} logits。这与草稿对候选的排序是两个方向的检查。[目标模型原始计数](../runs/spark-solo-007/target-audit/target-summary.json)

## 逐轮源码实验

RSI 读取诊断和上一轮的计数与 HTTP 速度，从限定的源码改动中选下一项。两台机器分别编译实际使用的 HTTP 和 rank 二进制，并核对进程散列。测速时关闭逐 token 诊断。首位对照在两版使用同一原生 profiling 设置。每个版本在九道开发题上各测两遍速度，另行重放全部九题测首位命中。

| 版本 | 引擎改动 | 送验首位命中 | 解码 token/s | 端到端 token/s |
| --- | --- | ---: | ---: | ---: |
"""
labels={'CACHED':'保留开发集首位命中最高的预测器，复用草稿索引和已上传的种子 token','solo-006':'基线','HINT2':'上一轮偏离正确路径后的目标预测，为同一候选首位加 2 分','HINT4MISS':'上一轮首位失配时，对该目标提示加 4 分','TAP':'首位草稿查询增加一份最近的目标 KV','TAPALL':'三个草稿查询各增加一份最近的目标 KV'}
for k,v in sel['history'].items():
    f=v['first'];text+=f"| {k} | {labels[k]} | {f['hits']}/{f['issued']}（{f['rate']:.2%}） | {v['tps']:.2f} | {v['e2e']:.2f} |\n"
text+=f"""
## 冻结后的独立测试

在打开新题前冻结 {arm}。六道新题按 ABBA 顺序交替测速，若配对速度变化异号，再做一次同样的 ABBA 并合并。首位命中由每版本六题各两次的独立原生重放得到。输出文本、token 指纹、用量与自然结束原因完全匹配。

| 指标 | solo-006 | {arm} |
| --- | ---: | ---: |
| 已送验首位命中 | {ah['hits']}/{ah['issued']}（{ah['rate']:.2%}） | {bh['hits']}/{bh['issued']}（{bh['rate']:.2%}） |
| 神经草稿器全部首选的命中率 | {ah['all_rate']:.2%} | {bh['all_rate']:.2%} |
| 首位送验覆盖率 | {ah['coverage']:.2%} | {bh['coverage']:.2%} |
| 单请求解码 token/s | {a['tps']:.2f} | {b['tps']:.2f} |
| 端到端 token/s | {a['e2e']:.2f} | {b['e2e']:.2f} |
| 平均首 token 延迟 | {1000*a['ttft']:.0f} ms | {1000*b['ttft']:.0f} ms |

首位命中率变化 {(bh['rate']-ah['rate'])*100:+.2f} 个百分点，解码变化 {(b['tps']/a['tps']-1)*100:+.2f}%。配对速度变化为 {', '.join(f'{(v-1)*100:+.2f}%' for v in d['pairs'])}。这轮未达到 120 token/s。[独立测试原始决策](../runs/spark-solo-007/decision.json) · [逐轮评选](../runs/spark-solo-007/selection.json)

"""
if release['deployed']:
    dest=Path('domains/spark/patches/solo-first-draft-hit');dest.mkdir(exist_ok=True)
    for n in ['candidate.patch','increment.patch','proposal.json']:shutil.copyfile(r/arm/n,dest/n)
    shutil.copyfile('domains/spark/patches/solo-draft-acceptance/profile.json',dest/'profile.json')
    p=read(r/'release/production-test.json');text+=f"两台机器已部署 {active}。正式服务串行重跑三道历史题，每题两次，解码 {p['tps']:.2f} token/s，端到端 {p['e2e']:.2f} token/s。四并发回归通过。head 上的 `~/.local/state/spark-rsi/deployments/solo-007/rollback.sh` 可恢复 solo-006。[上线复测](../runs/spark-solo-007/release/production-test.json) · [源码改动](../domains/spark/patches/solo-first-draft-hit/increment.patch)\n"
else:
    p=read(r/'retained-service.json');text+=f"两个指标未同时通过。正式服务已恢复 {active}。三道历史题各重跑两次，解码 {p['tps']:.2f} token/s，端到端 {p['e2e']:.2f} token/s，输出与基线一致。[恢复后实测](../runs/spark-solo-007/retained-service.json)\n"
text+='\n已核对双机启动配置、镜像、PID 1 可执行文件、健康状态和回滚入口。[双机最终状态](../runs/spark-solo-007/final-health.json)\n'
doc=Path('docs/spark-single-stream-rsi-007.md');doc.write_text(text)
for target in re.findall(r'\]\(([^)]+)\)',text):assert target.startswith('https://') or (doc.parent/target).exists(),target
idx=Path('README.spark.md');s=idx.read_text();heading='## TensorFold 引擎模式（当前版本）\n\n';line=f"本轮用相同前缀诊断 solo-006 的首位草稿错误。独立题的首位命中率从 {ah['rate']:.2%} 变为 {bh['rate']:.2%}，解码从 {a['tps']:.2f} 变为 {b['tps']:.2f} token/s。当前线上为 {active}。[原因诊断、实测与回滚](docs/spark-single-stream-rsi-007.md)\n\n"
if line not in s:idx.write_text(s.replace('当前线上为 solo-006。[拒绝位置','该轮上线 solo-006。[拒绝位置').replace(heading,heading+line,1))
