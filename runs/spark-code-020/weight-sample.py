"""Read small deterministic samples from the two deployed rank caches. Emit aggregates only."""
from pathlib import Path
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
program=r'''
import collections,hashlib,json,math,pathlib,random,re,struct,sys,zlib
rank=int(sys.argv[1])
folder='deepseek-1017-data/hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'deepseek-1017-data/rank-cache'
files=list(pathlib.Path(folder).glob(f'rank{rank}of2-*.bin'));assert len(files)==1
buckets=collections.defaultdict(list)
hist=collections.Counter(); sizes=collections.Counter(); kinds=collections.Counter(); whole=hashlib.sha256()
with files[0].open('rb') as f:
    end=f.seek(-16,2);off=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(off);rows=json.loads(f.read(end-off))
    for key,dtype,shape,offset,length in rows:
        m=re.match(r'layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\|.*\|tr$',key)
        if m:
            layer,expert,projection=map(int,m.groups());k2=shape[2]//8
            assert dtype=='int16' and 2<=k2<=16
            buckets[layer,projection,k2].append((expert,offset,length))
    rng=random.Random(20)
    for (layer,proj,k2),options in sorted(buckets.items()):
        expert,offset,length=rng.choice(sorted(options));n=65536
        f.seek(offset+rng.randrange((length-n)//16+1)*16);data=f.read(n);assert len(data)==n
        whole.update(data);hist.update(data);kinds[k2]+=1
        for mode,x in [('raw',data),('int16-byte-shuffle',data[::2]+data[1::2])]:
            compressed=zlib.compress(x,6);assert zlib.decompress(compressed)==x
            sizes[mode]+=len(compressed)
n=sum(hist.values())
print(json.dumps(dict(rank=rank,sha256=whole.hexdigest(),bytes=n,buckets=len(buckets),distinct_layers=len({k[0] for k in buckets}),sample_counts_by_k2=kinds,byte_entropy_bits=-sum(v/n*math.log2(v/n) for v in hist.values()),compressed_bytes=sizes)))
'''
def sample(i):
    got=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',cfg['hosts'][i],'python3 - '+str(i)],input=program,text=True,capture_output=True,check=True)
    d=json.loads(got.stdout);assert d['distinct_layers']==40
    return d
with pair_lock():
    preflight(cfg)
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(sample,range(2)))
    preflight(cfg)
(r/'weight-sample.json').write_text(json.dumps(res,indent=2)+'\n')
print([(x['bytes'],x['byte_entropy_bits'],x['compressed_bytes']) for x in res])
