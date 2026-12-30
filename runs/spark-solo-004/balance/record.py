import json
from pathlib import Path
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
b=read(r/'BUDGET12/confirm/result.json');q=read(r/'BUDGET12/phases/profile.json')
baseline=read(r.parent/'solo-003/screen/result.json')['rows']
reqs=[x for x in q['head'] if 'token_sha' in x]
assert len(reqs)==3 and all(x['token_sha']==baseline[int(x['name'])]['engine']['token_sha'] and x['tokens']==baseline[int(x['name'])]['usage']['completion_tokens'] and x['reason']=='stop' for x in reqs)
assert b['match'] and read(r/'decision.json')['qualified'] is False
assert read(r/'final-health.json')['ranks']['head']['tag'].endswith(':solo-004')
def timings(path):
 p=read(path)
 return {k:next(x['round_clock_us'] for x in xs if 'round_clock_us' in x) for k,xs in p.items()}
clocks={name:timings(p/'profile.json') for name,p in [('solo-003',r.parent/'phases'),('solo-004',r.parent/'EXPERT_FIRST/phases'),('12 MiB 候选',r/'BUDGET12/phases')]}
doc=Path('docs/spark-single-stream-rsi-004.md')
title='## 第四轮：扩大窄窗口预取预算'
s=doc.read_text().split(title)[0].rstrip()+'\n\n'
a=b['scores']['A'];c=b['scores']['B']
s+=title+'\n\n原生复测显示，提前预取共享专家把两端专家阶段各缩短约 0.6 ms，同时路由阶段各增加约 0.5 ms。RSI 查看开发题和两个构建的双机时钟后提出扩大单次预取预算。候选保留 solo-004 的预取顺序，将同一个窗口的预算由 8 MiB 增至 12 MiB。[模型反馈](../runs/spark-solo-004/balance/proposal.json) · [增量补丁](../runs/spark-solo-004/balance/BUDGET12/increment.patch)\n\n'
s+='| 原生重放，每轮 ms | head 专家 | head 路由 | worker 专家 | worker 路由 |\n|---|---:|---:|---:|---:|\n'
for name,t in clocks.items():
 v=[t[rank][field][0]/1000 for rank in ('head','worker') for field in ('moe','m_rt')]
 s+='| '+name+' | '+' | '.join(f'{n:.3f}' for n in v)+' |\n'
s+=f"\n九道开发题按 solo-004、候选、候选、solo-004 的顺序执行。两版各计 18 个请求、2482 个输出 token，输出全部一致。预取预算增至 12 MiB 后，单请求生成由 {a['tps']:.3f} 降至 {c['tps']:.3f} token/s（{(c['tps']/a['tps']-1)*100:+.2f}%），两次配对均回退。该候选在开发阶段淘汰，第二份独立题集保持封存。两台 Spark 已恢复 solo-004，进程哈希、镜像、启动配置、健康状态与回滚入口均已核验。[开发对照](../runs/spark-solo-004/balance/BUDGET12/confirm/result.json) · [双机时钟](../runs/spark-solo-004/balance/BUDGET12/phases/profile.json) · [最终线上核验](../runs/spark-solo-004/balance/final-health.json)\n"
doc.write_text(s)
p=Path('README.spark.md');p.write_text(p.read_text().replace('三项源码实验中，预取补丁的独立题生成速度为','共实测四项源码改动。通过晋级的预取补丁在独立题上的生成速度为'))
