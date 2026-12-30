"""Select the actual packed expert trellis segments of this frozen joint forward."""
import json,re,sys
from pathlib import Path
rank=int(sys.argv[1]);work=Path(sys.argv[2])
mask=json.loads((work/'masks.json').read_text())
used=[set(v['experts']) for v in mask]
folder='hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache'
p,=(Path.home()/'deepseek-1017-data'/folder).glob(f'rank{rank}of2-*.bin')
with p.open('rb') as f:
    end=f.seek(-16,2);off=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(off);meta=json.loads(f.read(end-off))
spans=[];keys=set()
for key,dt,shape,start,size in meta:
    m=re.match(r'layers\.(\d+)\.ffn\.(?:experts\.(\d+)|shared_experts)\.(w[123])\|.*\|tr$',key)
    if not m:continue
    li=int(m[1]);expert=int(m[2]) if m[2] else 384
    if li>=40 or expert not in used[li]:continue
    ident=(li,expert,m[3]);assert ident not in keys;keys.add(ident)
    assert start>=0 and size%32==0 and start+size<=off
    spans.append((li,start,size))
assert len(keys)==3*sum(map(len,used))
by_offset=sorted((a,a+b) for _,a,b in spans)
assert all(x[1]<=y[0] for x,y in zip(by_offset,by_offset[1:]))
with (work/'extents').open('w') as f:
    print(p,file=f)
    for row in sorted(spans): print(*row,file=f)
