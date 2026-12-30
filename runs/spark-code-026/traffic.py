"""Count distinct packed attention weights in the serving rank caches."""
import json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
probe=r"""
import json,sys,re,pathlib
rank=int(sys.argv[1])
folder='hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache'
p,=list((pathlib.Path('deepseek-1017-data')/folder).glob(f'rank{rank}of2-*.bin'))
with p.open('rb') as f:
    end=f.seek(-16,2);off=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(off);meta=json.loads(f.read(end-off))
layers=[{} for _ in range(40)];spans=[]
for k,dt,shape,start,n in meta:
    if not k.endswith('|tr'): continue
    match=re.match(r'^layers\.(\d+)\.attn\.(wq_a|wq_b|wkv|wo_a\.slice\.\d+|wo_b)\|',k)
    if match:
        li=int(match[1])
        if li>=40:continue
        assert match[2] not in layers[li];layers[li][match[2]]=n
    elif not re.match(r'^layers\.\d+\.ffn\.(?:experts\.\d+|shared_experts?)\.w[123]\|',k):continue
    assert 0<=start<start+n<=off
    spans.append((start,start+n))
spans.sort();assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
assert all(len(d)==8 and {'wq_a','wq_b','wkv','wo_b'}<=d.keys() for d in layers)
print(json.dumps(dict(file=p.name,layers=layers,total=sum(sum(d.values()) for d in layers))))
"""
def inspect(i):
    s=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',cfg['hosts'][i],f'python3 - {i}'],input=probe,text=True,check=True,capture_output=True)
    return json.loads(s.stdout)
with ThreadPoolExecutor(2) as pool:ranks=list(pool.map(inspect,range(2)))
access=json.loads((r/'access.json').read_text())
rows={}
for name in ['control','ideal']:
    layers=access[name];expert=sum(l['bytes'] for l in layers)
    rows[name]=dict(expert_bytes=expert,last_layer_bytes=layers[-1]['bytes'],dense_bytes_per_rank=[d['total'] for d in ranks],optimistic_ms_per_rank=[(expert+d['total']-128*1024**2)/273e6 for d in ranks])
calibration=json.loads(Path('runs/spark-code-020/bandwidth.json').read_text())
budget=json.loads(Path('runs/spark-code-024/oracle/result.json').read_text())['target_ms']
for values in rows.values():
    values['required_gb_s_for_target']=(values['expert_bytes']+min(values['dense_bytes_per_rank'])-128*1024**2)/(budget*1e6)
    values['ms_at_measured_streaming_rate']={name:(values['expert_bytes']+values['dense_bytes_per_rank'][i]-128*1024**2)/(calibration[name]['median_gb_s']*1e6) for i,name in enumerate(('head','worker'))}
write_json(r/'traffic.json',dict(ranks=ranks,rows=rows,assumptions='One fetch per selected packed payload interval, up to 128 MiB carried across calls, 273 GB/s per rank. Omits other tensors, network, computation and draft generation. Conditional weight-traffic budget, not measured DRAM traffic.'))
print(rows)
