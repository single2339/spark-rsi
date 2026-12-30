import json, shutil
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
s=read(r/'selection.json');d=read(r/'decision.json');release=read(r/'release-decision.json');health=read(r/'final-health.json')
assert all(x['tag'].endswith(':'+release['active']) for x in health['ranks'].values())
arm=s['selected'];active=release['active']
a,b=[d['scores'][k] for k in 'AB']
doc=Path('docs/spark-single-stream-rsi-006.md')
text='''# TensorFold 单请求草稿拒绝与验证效率

两台 DGX Spark 以 TP=2 运行同一个 DeepSeek-V4.1-Flash-1017 请求。草稿器提出候选，原目标模型贪心验证，遇到第一个不匹配就停止接受后续草稿。每轮接受数仅统计目标模型接受的草稿 token，不含目标模型自己生成的纠正 token。

## 拒绝位置

用 solo-005 源码加入追踪，在九道中文开发题上记录每次送验的 token、目标预测和最终序列。各题的接受数、送验数和轮数与原生计数器相符，完整输出 token 指纹与服务基线相符。

| 草稿位置 | 已送入验证窗口 | 前缀正确且仍有目标输出 | 接受 | 在此首次失配 |
| --- | ---: | ---: | ---: | ---: |
'''
diag=read(r/'trace/diagnosis.json')
for j in (1,2,3):
    q=diag['positions'];text+=f"| {j} | {q[f'issued_{j}']} | {q[f'reached_{j}']} | {q[f'accepted_{j}']} | {diag['windows'][f'first_rejection_{j}']} |\n"
text+='''
共 655 轮。276 轮接受了整段草稿，9 轮没有送验草稿，4 轮提前遇到输出终点。共有 890 个神经草稿在送验前被裁掉。按同一前缀回看，其中 93 个仍能连续命中。该数值是固定窗口回放的机会量，窗口一旦改变，后续轮次也会改变。[原始计数](../runs/spark-solo-006/trace/diagnosis.json)

## 草稿打分

另一组诊断在两张 GPU 上分别读取分片的神经 logits 与 Markov 偏置。在每个原始前缀下，比较 7 种偏置权重。原权重 1.0 在每个草稿位置重现线上选择。调到 1.2 后，第一位多猜对 17 次、少猜对 16 次，净增 1 次。第二位同样调整会净减 4 次。诊断插桩只用于选候选，速度来自无插桩的真实 HTTP 测试。[分位置校准数据](../runs/spark-solo-006/markov/diagnosis.json) · [裁剪阈值回放](../runs/spark-solo-006/margin-replay.json)

## RSI 逐轮对照

每个候选基于 solo-005 的累积补丁。RSI 使用局域网内的模型，读取诊断和前轮服务实测，从限定的源码改动中选择下一轮。head 独立编译实际运行的 HTTP 可执行文件，worker 独立编译实际运行的 rank 可执行文件。每次切换都核对两个运行进程的 SHA-256。开发集九题各跑两次。

| 版本 | 补丁 | 接受 / 验证轮数 | 草稿 token/轮 | 解码 token/s | 端到端 token/s |
| --- | --- | ---: | ---: | ---: | ---: |
'''
for k,v in {'solo-005':s['baseline'],**s['training']}.items():
    spec={} if k=='solo-005' else read(r/k/'proposal.json')['mutation']
    label=[]
    if 'alpha' in spec:label.append(('首位' if spec['positions']=='first' else '各位')+f" Markov 权重 {spec['alpha']}")
    if 'floor' in spec:label.append(f"累计存活概率达到 {spec['floor']} 时多验一位")
    text+=f"| {k} | {'、'.join(label) or '基线'} | {v['accepted']} / {v['rounds']} | {v['per_round']:.4f} | {v['tps']:.2f} | {v['e2e']:.2f} |\n"
text+=f"""
## 冻结后的独立测试

RSI 冻结 {arm} 后，使用六道未参与选型的新题做 ABBA 配对。A 是 solo-005，B 是候选。每个请求自然结束，核对全部文本、token 指纹、用量、结束原因和无前缀缓存命中。解码速度排除首 token，端到端速度计入首 token 等待时间。

| 版本 | 接受 / 验证轮数 | 草稿 token/轮 | 解码 token/s | 端到端 token/s | 平均首 token |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
for k,v in [('solo-005',a),(arm,b)]:
    text+=f"| {k} | {v['accepted']} / {v['rounds']} | {v['per_round']:.4f} | {v['tps']:.2f} | {v['e2e']:.2f} | {v['ttft']*1000:.0f} ms |\n"
text+=f"\n两版各生成 {a['tokens']} 个 token。每轮接受数变化 {(b['per_round']/a['per_round']-1)*100:+.2f}%，解码速度变化 {(b['tps']/a['tps']-1)*100:+.2f}%。本轮未达到 120 token/s。\n"
text+='\n各配对解码变化为 '+ '、'.join(f'{100*(x-1):+.2f}%' for x in d['pairs'])+'。小幅差异描述的是该测试集上的观测值。[独立测试决策](../runs/spark-solo-006/decision.json)\n'
nd=read(r/'selected-trace/diagnosis.json')
t=nd['totals'];win=nd['windows'];den=nd['positions']['reached_1']
text+=f"\n冻结候选还用九题开发集重跑了逐 token 追踪。共 {t['rounds']} 轮，送验 {t['drafted']} 个草稿，接受 {t['accepted']} 个。首位送验 {den} 次，首位失配 {win.get('first_rejection_1',0)} 次。该追踪单独运行，插桩用时不计入性能指标。[候选拒绝位置复测](../runs/spark-solo-006/selected-trace/diagnosis.json)\n"
if release['deployed']:
    dest=Path('domains/spark/patches/solo-draft-acceptance');dest.mkdir(exist_ok=True)
    for n in ['candidate.patch','increment.patch','proposal.json']:shutil.copyfile(r/arm/n,dest/n)
    shutil.copyfile('domains/spark/patches/solo-narrow-expert-gate/profile.json',dest/'profile.json')
    prod=read(r/'release/production-test.json')
    text+=f"\n双机已升级到 {active}。线上复测历史三题各两次，解码 {prod['tps']:.2f} token/s，端到端 {prod['e2e']:.2f} token/s。多请求回归已通过。head 上的 `~/.local/state/spark-rsi/deployments/solo-006/rollback.sh` 可恢复 solo-005。[上线复测](../runs/spark-solo-006/release/production-test.json) · [晋级补丁](../domains/spark/patches/solo-draft-acceptance/increment.patch)\n"
else:
    text+='\n本批次未晋级。实验已恢复 solo-005，两个进程的镜像和可执行文件均已核验。\n'
text+='\n[双机最终状态](../runs/spark-solo-006/final-health.json) · [开发集与选型](../runs/spark-solo-006/selection.json)\n'
doc.write_text(text)
idx=Path('README.spark.md');content=idx.read_text();mark='## TensorFold 引擎模式（当前版本）\n\n'
new=f"以 solo-005 为基线追踪草稿拒绝位置并实测三个引擎补丁。冻结候选在独立题上的每轮接受数为 {b['per_round']:.3f}，基线为 {a['per_round']:.3f}。解码为 {b['tps']:.2f} 与 {a['tps']:.2f} token/s。当前线上为 {active}。[拒绝位置、双机对照与回滚](docs/spark-single-stream-rsi-006.md)\n\n"
if new not in content:idx.write_text(content.replace('当前线上为 solo-005。[逐核实测','该轮上线 solo-005。[逐核实测').replace(mark,mark+new,1))
