import hashlib,json,os,re
from pathlib import Path
folder=Path('deepseek-1017-data')/('hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache')
path,=folder.glob(f'rank{rank}of2-*.bin')
with path.open('rb') as f:
    end=f.seek(-16,2);index=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(index);records=json.loads(f.read(end-index))
    spans={}
    for key,_,shape,offset,n in records:
        m=re.fullmatch(r'layers[.](\d+)[.]ffn[.](experts[.](\d+)|shared_experts?)[.]w([123])[|].*[|]tr',key)
        if m:
            l=int(m[1]);e=384 if m[3] is None else int(m[3]);j=int(m[4])
            if e in protocol['active'][l]:
                assert (l,e,j) not in spans and n%128==0
                spans[l,e,j]=(offset,n)
    totals=[];digest=hashlib.sha256()
    for l,es in sorted(protocol['active'].items()):
        row=dict(layer=l,experts=len(es),scanned=0,native_bytes=0,equal32_bytes=0,equal128_bytes=0)
        for j in (1,2,3):
            matrices=[spans[l,e,j] for e in es]
            row['native_bytes']+=sum(n for _,n in matrices)
            for start in range(0,max(n for _,n in matrices),262144):
                width=262144 if l in protocol['full_layers'] else 4096
                parts=[]
                for off,n in matrices:
                    if n<=start:continue
                    chunk=os.pread(f.fileno(),min(n-start,width),off+start)
                    assert len(chunk)==min(n-start,width) and len(chunk)%128==0
                    parts.append(chunk);digest.update(chunk);row['scanned']+=len(chunk)
                for block,field in [(32,'equal32_bytes'),(128,'equal128_bytes')]:
                    for pos in range(0,max(map(len,parts)),block):
                        words=[p[pos:pos+block] for p in parts if pos<len(p)]
                        row[field]+=(len(words)-len(set(words)))*block
        totals.append(row)
out={field:sum(x[field] for x in totals) for field in ('scanned','native_bytes','equal32_bytes','equal128_bytes')}
print(json.dumps(dict(**out,rank=rank,sha256=digest.hexdigest(),layers=totals)))
