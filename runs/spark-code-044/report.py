from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
f=read(r/'final.json');g=f['independent']['test']
d=f['development'];orig=g['original-vs-035']['rps']['original']
p=g['original-vs-035']['rps']['035'];c=g['035-vs-window']['rps']['window']
summary=dict(recommended=f['recommended'],rps=dict(original=orig,parent=p,candidate=c),recommended_ratio=p/orig if f['recommended']=='035' else c/orig,
  target_rps=5*orig,budget_ms=4000/(5*orig),train_gain=d['train']['035-vs-window']['mean_gain'],
  val_gain=d['validation']['035-vs-window']['mean_gain'],test_gain=g['035-vs-window']['mean_gain'],
  quality=read(r/'quality/passed.json'))
assert all(v['signature_match'] for v in [d['train']['035-vs-window'],d['validation']['035-vs-window'],*g.values()])
write_json(r/'service-summary.json',summary)
doc=Path('docs/spark-shared-weight-cache.md')
text=doc.read_text()
if '## 完整 HTTP' not in text:
    with doc.open('a') as w:
        w.write(f"""
## 完整 HTTP 请求与晋级结论

四组配对的平均吞吐增益为训练 {summary['train_gain']:+.2%}、验证 {summary['val_gain']:+.2%}、新独立集 {summary['test_gain']:+.2%}。验证集中，035 四次均将四个请求合并。候选一次合并四个，两次拆为两个双请求组，一次合并三个。保留所有实测组，三个集合仍需分别满足正增益门槛。[冻结协议](../runs/spark-code-044/protocol.json) · [逐批调度](../runs/spark-code-044/development/dispatch.jsonl)

| 本轮新独立集 | 有效请求/秒 |
|---|---:|
| 原始部署 | {orig:.3f} |
| 推荐版本 035 | {p:.3f} |
| 候选 044 | {c:.3f} |
| 同负载五倍目标 | {5*orig:.3f} |

按四轮有效请求总数除以总耗时，035 为原版的 {p/orig:.3f} 倍。五倍对应四个请求合计 {summary['budget_ms']:.1f} ms。本轮维持 035 为推荐版本，实机恢复原始部署。[原始计时与决策](../runs/spark-code-044/final.json) · [独立测试后恢复](../runs/spark-code-044/independent/final-health.json)
""")
index=Path('README.spark.md');s=index.read_text()
if '第 044 轮' not in s:
    pos=s.index('第 043 轮')
    line=f'第 044 轮对共享专家的压缩权重设置 CUDA L2 缓存窗口。训练 {summary["train_gain"]:+.2%}、验证 {summary["val_gain"]:+.2%}、独立 {summary["test_gain"]:+.2%}，保留 035。本轮 035 实测 {p:.3f}、原版 {orig:.3f} 个有效请求/秒。[权重复用、源码、双机质量和独立测试](docs/spark-shared-weight-cache.md)\n\n'
    index.write_text(s[:pos]+line+s[pos:])
