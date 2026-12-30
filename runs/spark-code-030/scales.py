"""Check full rank-cache gate/up input scales and each native 128-element block."""
import json
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight
from spark_rsi.evolve import write_json
root = Path(__file__).parent
cfg = json.loads(Path('domains/spark/engine-config.json').read_text())
remote = """
import hashlib,json,pathlib,re,sys
rank=int(sys.argv[1])
folder=pathlib.Path('deepseek-1017-data') / ('hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache')
p,=folder.glob(f'rank{rank}of2-*.bin')
with p.open('rb') as f:
    end=f.seek(-16,2); off=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(off); records=json.loads(f.read(end-off))
    spans={}
    for key,dtype,shape,offset,n in records:
        match=re.fullmatch(r'layers[.](\\d+)[.]ffn[.](experts[.]\\d+|shared_experts?)[.]w([13])[|].*[|]suh',key)
        if match:
            assert dtype=='float16' and shape==[5120] and n==10240
            layer,ex,proj=match.groups()
            spans[int(layer),ex,int(proj)]=offset
    pairs=[(li,ex) for li,ex,j in spans if j==1]
    assert len(pairs)==40*385
    summary=[];dig=hashlib.sha256()
    for li in range(40):
        equal=blocks=0;vecs=set()
        for _,ex in sorted(k for k in pairs if k[0]==li):
            data=[]
            for j in (1,3):
                f.seek(spans[li,ex,j]);d=f.read(10240);assert len(d)==10240
                data.append(d);dig.update(d);vecs.add(hashlib.sha256(d).digest())
            a,b=data
            equal+=a==b
            blocks+=sum(a[i:i+256]==b[i:i+256] for i in range(0,10240,256))
        summary.append(dict(layer=li,matched_vectors=equal,matched_blocks=blocks,unique_vectors=len(vecs)))
    print(json.dumps(dict(rank=rank,pairs=len(pairs),blocks=len(pairs)*40,layers=summary,sha256=dig.hexdigest())))
"""
def check(rank):
    cmd=['/usr/bin/ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes',cfg['hosts'][rank],'python3 - '+str(rank)]
    return json.loads(subprocess.check_output(cmd,input=remote,text=True))
with pair_lock():
    preflight(cfg)
    with ThreadPoolExecutor(2) as pool:
        data=list(pool.map(check,range(2)))
    preflight(cfg)
write_json(root/'scales.json',data)
for d in data:
    print(d['rank'],d['pairs'],sum(l['matched_vectors'] for l in d['layers']),d['blocks'],sum(l['matched_blocks'] for l in d['layers']))
