"""Minimum arrivals into L2 for the round sets, conditional on unique trellises and L2-only retention."""
from pathlib import Path
import json,subprocess
from spark_rsi.evolve import write_json
root=Path(__file__).parent
trace=json.loads(Path('runs/spark-code-008/route-identity/measure/profile.json').read_text())
costs=json.loads(Path('runs/spark-code-006/routes-16/summary.json').read_text())
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
probe="""import ctypes as c,json
d=c.CDLL('libcuda.so.1')
assert d.cuInit(0)==0
out={}
for key,code in [('sm_count',16),('l2_bytes',38),('max_persisting_l2_bytes',108)]:
 v=c.c_int()
 assert d.cuDeviceGetAttribute(c.byref(v),code,0)==0
 out[key]=v.value
print(json.dumps(out))
"""
result={}
for host,role in zip(cfg['hosts'],['head','worker'],strict=True):
    device=json.loads(subprocess.run(['/usr/bin/ssh','-oBatchMode=yes',host,'python3 -'],text=True,input=probe,capture_output=True,check=True).stdout)
    rounds=costs[role]['rounds']; assert len(rounds)==13
    by_round=[r['gate_up']+r['down'] for r in rounds]
    assert sum(by_round)==json.loads(Path('runs/spark-code-008/paired-read/summary.json').read_text())[role]['bytes']
    assert sum('identity_rows' in r for r in trace[role])==len(rounds)
    limit=sum(min(device['l2_bytes'],x) for x in by_round)
    result[role]=dict(host=host,device=device,round_unique_bytes=by_round,logical_bytes=sum(by_round),
                      max_retained_bytes_including_initial=limit,min_arriving_into_l2=sum(by_round)-limit,
                      max_saved_fraction=limit/sum(by_round))
write_json(root/'cache-bound.json',result)
print([(k,v['min_arriving_into_l2'],v['max_saved_fraction']) for k,v in result.items()])
