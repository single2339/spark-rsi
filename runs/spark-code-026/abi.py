"""Check packed expert slab dimensions against the public grouped-GEMM entry point."""
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent;cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
probe=r"""
import pathlib,re,json,sys,collections
rank=int(sys.argv[1])
folder='hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache'
p,=(pathlib.Path('deepseek-1017-data')/folder).glob(f'rank{rank}of2-*.bin')
with p.open('rb') as f:
    end=f.seek(-16,2);offset=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(offset);meta=json.loads(f.read(end-offset))
slabs=collections.defaultdict(list);routed=collections.defaultdict(set)
for key,dt,sh,off,n in meta:
    if not key.endswith('|tr'):continue
    m=re.match(r'^layers\.(\d+)\.ffn\.(experts\.\d+|shared_experts?)\.w([123])\|',key)
    if m:
        li=int(m[1])
        if li<40:
            assert dt=='int16' and sh[2]%8==0 and n==2*sh[0]*sh[1]*sh[2]
            slabs[li,int(m[3])].append(sh)
            if m[2].startswith("experts."):routed[li,int(m[3])].add(tuple(sh))
assert len(slabs)==120 and all(len(v)==385 for v in slabs.values())
different=sum(len({tuple(s) for s in v})!=1 for v in slabs.values())
noninteger=sum(any(s[2]%16 for s in v) for v in slabs.values())
print(json.dumps(dict(projection_slabs=len(slabs),mixed_shape_slabs=different,routed_only_uniform_slabs=sum(len(v)==1 for v in routed.values()),half_bit_slabs=noninteger,half_bits=sorted({s[2]//8 for v in slabs.values() for s in v}))))
"""
def inspect(i):
    s=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',cfg['hosts'][i],f'python3 - {i}'],input=probe,text=True,check=True,capture_output=True)
    return json.loads(s.stdout)
with ThreadPoolExecutor(2) as pool:ranks=list(pool.map(inspect,range(2)))
assert ranks[0]==ranks[1]
write_json(r/'external-abi.json',dict(revision='6a1ffc34866e23f484574ce1922a8bca93eb33b2',ranks=ranks,stock_eligible=False,reason='exl3_moe_gemm exposes FP16/BF16 after svh, rather than the raw FP32 gate/up partials required by the existing epilogue.',external_gpu_launches=0))
print(ranks)
