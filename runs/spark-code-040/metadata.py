import json,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
source="""
import json,sys,pathlib,re
rank=int(sys.argv[1])
folder='hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache'
p,=list((pathlib.Path('deepseek-1017-data')/folder).glob(f'rank{rank}of2-*.bin'))
with p.open('rb') as f:
    end=f.seek(-16,2);off=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(off);meta=json.loads(f.read(end-off))
spans=[]; parts={}
for k,dt,shape,start,n in meta:
    assert start>=0 and start+n<=off
    spans.append((start,start+n,k))
    if re.search(r'ffn\\.(shared_experts?|experts\\.\\d+)\\.w[123]',k):continue
    if not k.startswith('layers.') or int(k.split('.')[1])<40:parts[k]=[dt,shape,start,n]
spans.sort()
assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
print(json.dumps(dict(file=p.name,parts=parts,total_disjoint_entries=len(spans))))
"""
def read(node):
 i,host=node
 result=subprocess.run(['ssh','-o','BatchMode=yes',host,'python3 - '+str(i)],input=source,text=True,capture_output=True,check=True)
 return json.loads(result.stdout)
with ThreadPoolExecutor(2) as pool:write_json(r/'rank-segments.json',list(pool.map(read,enumerate(cfg['hosts']))))
