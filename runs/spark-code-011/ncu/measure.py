from pathlib import Path
import json
from spark_rsi.engine_code import phase_profile,pair_lock
p=Path(__file__).parent
def read(f):return json.loads(Path(f).read_text())
cal=read(p.parent/'cache-bound.json')
import csv
for node in cal.values():
    f=p.parent/(node['host'].split('@')[1]+'-only-fill.json')
    s=read(f)['fill']['stdout']
    t=list(csv.reader(l for l in s.splitlines() if l.startswith('"')))
    row=dict(zip(t[0],t[-1]))
    n=int(row['lts__d_sectors_fill_sysmem.sum'])*32
    assert abs(n/(64*1024**2)-1)<.02 and int(row['profiler__replayer_passes'])==1,(n,row['profiler__replayer_passes'])
with pair_lock():
    phase_profile(read('domains/spark/engine-config.json'),read('runs/spark-code-010/workloads.json')['train'],
       read('runs/spark-code-006/routes-16/protocol.json')['profile'],p/'measure',read(p/'trace-build.json')['sha256'],expert_markers=False,nsight_compute=True)
