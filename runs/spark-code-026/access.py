"""Audit expert weight paths traversed by a perfect-draft research batch."""
from pathlib import Path
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
prior=read('runs/spark-code-024/oracle/protocol.json')
binary=read('runs/spark-code-009/trace-build.json')['sha256']
cfg=read('domains/spark/engine-config.json')
protocol={**prior,'binary':binary}
write_json(r/'access-protocol.json',protocol)
out=r/'access'
if not (out/'head.log').exists():replay(cfg,prior['profile'],binary,prior['requests'],out)
expected=read('runs/spark-code-024/oracle/result.json')['ranks']['head']
rs={}
for role in ['head','worker']:
    records=[json.loads(v) for v in (out/(role+'.log')).read_text().splitlines() if v.startswith('{')]
    bursts=[v for v in records if 'prefill_access' in v]
    assert len(bursts)==40*len(expected)
    if role=='head':
        replies={v['name']:v['reply'] for v in records if 'reply' in v}
        for i,ref in enumerate(expected):
            for j,q in enumerate(prior['requests'][i*4:i*4+4]):
                assert replies[q['name']]==ref['predicted'][j][-1:],(q['name'],replies[q['name']])
    rs[role]=[]
    for i,ref in enumerate(expected):
        layers=bursts[i*40:i*40+40]
        assert [v['prefill_access'] for v in layers]==list(range(40))
        assert all(v['group']==4 and v['rows']==ref['rows'] for v in layers)
        rs[role].append(layers)
assert rs['head']==rs['worker']
assert rs['head'][0]==rs['head'][1]==rs['head'][4] and rs['head'][2]==rs['head'][3]
write_json(r/'access.json',dict(control=rs['head'][1],ideal=rs['head'][2],ranks_agree=True))
print([(ref['mode'],sum(v['bytes'] for v in burst)) for ref,burst in zip(expected,rs['head'])])
