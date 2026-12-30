"""Measure exact bit-plane encodings on the actual EXL3 rank file inside the serving container."""
import ctypes
import ctypes.util
import hashlib
import json
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

rank = int(sys.argv[1])
work = Path(sys.argv[2])
work.mkdir(exist_ok=True)
root = Path('/rank-cache') if rank else Path('/hf/tensorfold-dsv41/ms-1e8f3/rank-cache')
path, = root.glob(f'rank{rank}of2-*.bin')
z = ctypes.CDLL(ctypes.util.find_library('zstd'))
for name in ('ZSTD_compressBound', 'ZSTD_compress', 'ZSTD_decompress', 'ZSTD_isError'):
    getattr(z, name).restype = ctypes.c_size_t
z.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
z.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
z.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
tmp = ctypes.create_string_buffer(z.ZSTD_compressBound(128*1024))
back = ctypes.create_string_buffer(128*1024)
plane = np.arange(16, dtype=np.uint16)
pattern = re.compile(r'layers\.(\d+)\.ffn\.(experts\.(\d+)|shared_experts)\.(w[123])\|')
datasets = defaultdict(lambda: {'raw': bytearray(), 'data': bytearray(), 'desc': bytearray()})
rows = []

def encode(words, label):
    pages = words[:len(words)//512*512].reshape(-1, 16, 32)
    tail = words[pages.size:].tobytes()
    bits = ((pages[:,:,:,None] >> plane) & 1).astype(np.uint8)
    packed = np.ascontiguousarray(np.packbits(bits.transpose(0,1,3,2), axis=3, bitorder='little')).view('<u4')[...,0]
    # Invert the transpose, including byte/bit order, before benchmarking either codec.
    restored = np.unpackbits(packed.view('u1').reshape(-1,16,16,4), axis=3, bitorder='little')
    inverse = (restored.transpose(0,1,3,2).astype(np.uint16) << plane).sum(3,dtype=np.uint16)
    assert np.array_equal(inverse,pages)
    shuffled = packed.tobytes() + tail
    n = z.ZSTD_compress(tmp,len(tmp),shuffled,len(shuffled),3)
    assert not z.ZSTD_isError(n)
    actual = z.ZSTD_decompress(back,len(back),tmp,n)
    assert actual == len(shuffled) and back.raw[:actual] == shuffled
    group = datasets[label]
    raw_len = len(words)*2
    group['raw'].extend(pages.tobytes())
    old = len(group['data']) + len(group['desc'])
    lo = np.bitwise_and.reduce(pages.reshape(-1,512),axis=1)
    hi = np.bitwise_or.reduce(pages.reshape(-1,512),axis=1)
    for i,(base,mask) in enumerate(zip(lo,hi^lo)):
        offset = len(group['data'])//4
        group['desc'].extend(struct.pack('<IHH',offset,mask,base))
        keep = ((mask >> plane) & 1).astype(bool)
        group['data'].extend(np.ascontiguousarray(packed[i][:,keep]).tobytes())
    coded = len(group['data']) + len(group['desc']) - old + len(tail)
    return raw_len,coded,n,len(tail)

with path.open('rb') as inp:
    end=inp.seek(-16,2)
    pos,magic=struct.unpack('<Q8s',inp.read(16))
    assert magic==b'TFDSRK01' and 0<end-pos<128<<20
    inp.seek(pos)
    index=json.loads(inp.read(end-pos))
    totals=defaultdict(int)
    for key,dtype,shape,offset,length in index:
        m=pattern.match(key)
        if not m:continue
        li=int(m[1])
        kind=key.rsplit('|',1)[-1]
        if kind not in ('tr','suh','svh'):continue
        totals[kind]+=length
        if m[3] is not None and int(m[3]) not in {(17*li+7)%384,(53*li+113)%384}:continue
        assert length==np.prod(shape)*2
        if kind=='tr':
            count=8192
            starts=[((length//2-count)*q//8)//512*512 for q in (1,3,5,7)]
            assert len(set(starts))==4 and all(b>=a+count for a,b in zip(starts,starts[1:]))
        else:
            count=length//2;starts=[0]
        parts=[]
        for at in starts:
            inp.seek(offset+2*at);chunk=inp.read(count*2);assert len(chunk)==count*2
            parts.append(chunk)
        raw=b''.join(parts)
        label='tr' if kind=='tr' else 'scale'
        size,stored,shuf,tail=encode(np.frombuffer(raw,dtype='<u2'),label)
        rows.append(dict(layer=li,key=key,tensor_bytes=length,sample_bytes=size,plane_bytes=stored,shuffle_zstd_bytes=shuf,raw_tail_bytes=tail,sha256=hashlib.sha256(raw).hexdigest()))
assert len(rows)==40*3*3*3
for group,data in datasets.items():
    for kind,blob in data.items():(work/(group+'-'+kind+'.bin')).write_bytes(blob)
print(json.dumps(dict(rank=rank,file=path.name,index_expert_bytes=dict(totals),rows=rows)))
