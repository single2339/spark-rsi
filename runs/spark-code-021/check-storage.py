"""Compare rank-cache compressed data ranges with the byte charges in the route traces."""
from pathlib import Path
import json,subprocess,concurrent.futures
from spark_rsi.evolve import write_json
r=Path(__file__).parent
source=Path('runs/spark-code-018/prefix-budget.py')
ctx={'__file__':str(source)}
exec(compile(source.read_text().split('steps=[]')[0],str(source),'exec'),ctx)
program=r"""
from pathlib import Path
from collections import defaultdict,Counter
import json,re,sys
root=Path('deepseek-1017-data')
rank=int(sys.argv[1]);folder=root/('hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache')
files=list(folder.glob(f'rank{rank}of2-*.bin'));assert len(files)==1
sizes=defaultdict(int);spans=[];unknown=[];projection=Counter()
with files[0].open('rb') as f:
    end=f.seek(-16,2);offset=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(offset);meta=json.loads(f.read(end-offset))
    for key,dtype,shape,start,n in meta:
        if not key.endswith('|tr') or not '.ffn.' in key:continue
        m=re.match(r'layers\.(\d+)\.ffn\.(?:experts\.(\d+)|shared_experts?)\.w([123])\|',key)
        if not m:
            if len(unknown)<5:unknown.append(key)
            continue
        l=int(m[1]);e=int(m[2]) if m[2] else 384
        assert 0<=start<start+n<=offset
        sizes[l,e]+=n;spans.append((start,start+n));projection[l,e,m[3]]+=1
spans.sort()
assert all(a[1]<=b[0] for a,b in zip(spans,spans[1:]))
assert all(n==1 for n in projection.values())
print(json.dumps(dict(n=len(spans),samples=unknown,weights={f'{l},{e}':v for (l,e),v in sizes.items()},file=files[0].name)))
"""
hosts=json.loads(Path('domains/spark/engine-config.json').read_text())['hosts']
def check(i):
    s=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',hosts[i],'python3 - '+str(i)],input=program,text=True,check=True,capture_output=True)
    obs=json.loads(s.stdout);weights=obs.pop('weights');expected=ctx['sizes']
    wrong=[(l,e,n,weights.get(f'{l},{e}')) for l,layer in expected.items() for e,n in enumerate(layer) if weights.get(f'{l},{e}')!=n]
    obs.update(verified=len(weights),mismatches=len(wrong),examples=wrong[:3])
    return obs
with concurrent.futures.ThreadPoolExecutor(2) as pool:res=list(pool.map(check,(0,1)))
write_json(r/'storage.json',res)
print(res)
assert all(x['verified']==40*385 and x['mismatches']==0 for x in res)
