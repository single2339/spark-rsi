"""Sample native packed expert weights in place; independently code, decode and compare each page."""
import collections
import ctypes
import ctypes.util
import hashlib
import json
import math
import pathlib
import re
import sys
import zlib

rank=int(sys.argv[1])
folder=pathlib.Path('deepseek-1017-data')/('hf/tensorfold-dsv41/ms-1e8f3/rank-cache' if rank==0 else 'rank-cache')
path,=folder.glob(f'rank{rank}of2-*.bin')
z=ctypes.CDLL(ctypes.util.find_library('zstd') or 'libzstd.so.1')
z.ZSTD_compress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
z.ZSTD_decompress.argtypes=z.ZSTD_compress.argtypes[:-1]
for fn in (z.ZSTD_compress,z.ZSTD_decompress):fn.restype=ctypes.c_size_t
page=8192
encoded=ctypes.create_string_buffer(page*2);decoded=ctypes.create_string_buffer(page)
def zstd(data):
    n=z.ZSTD_compress(encoded,len(encoded),data,page,3)
    assert n<=len(encoded) and z.ZSTD_decompress(decoded,page,encoded,n)==page and decoded.raw==data
    return n
deflate=lambda data:zlib.compress(data,6)
freq=collections.Counter()
totals=collections.defaultdict(collections.Counter)
digest=hashlib.sha256()
with path.open('rb') as f:
    end=f.seek(-16,2);offset=int.from_bytes(f.read(8),'little');assert f.read(8)==b'TFDSRK01'
    f.seek(offset);records=json.loads(f.read(end-offset))
    seen=set()
    for key,dtype,shape,off,n in records:
        m=re.fullmatch(r'layers[.](\d+)[.]ffn[.](experts[.](\d+)|shared_experts?)[.]w([123])[|].*[|]tr',key)
        if not m:continue
        l=int(m[1]);e=int(m[3]) if m[3] else 384;j=int(m[4])
        # One expert from each quarter, rotated between layers, plus the shared expert.
        if e!=384 and e%96!=(37*l+13)%96:continue
        assert (l,e,j) not in seen and n>=page*6
        seen.add((l,e,j))
        for section in [1,3,5]:
            f.seek(off+(n//page*section//6)*page)
            sample=f.read(page);assert len(sample)==page
            digest.update(key.encode()+bytes([section])+sample)
            freq.update(sample)
            bins=totals['w'+str(j)];bins['raw']+=page;bins['pages']+=1
            packed=deflate(sample)
            assert zlib.decompress(packed)==sample
            shuffled=sample[::2]+sample[1::2];rebuilt=bytearray(page)
            rebuilt[::2]=shuffled[:page//2];rebuilt[1::2]=shuffled[page//2:]
            assert rebuilt==sample
            a=zstd(sample);b=zstd(shuffled)
            bins['deflate']+=len(packed);bins['zstd']+=a;bins['zstd_byte_shuffle']+=b
            bins['optimistic_best_with_raw']+=min(page,a,b,len(packed))
    assert len(seen)==40*3*5
total=sum(freq.values())
print(json.dumps(dict(rank=rank,shard=path.name,projections=len(seen),page_bytes=page,bytes=total,sha256=digest.hexdigest(),
                      byte_entropy_bits=-sum(n/total*math.log2(n/total) for n in freq.values()),totals=totals)))
