"""Test lossless compression locally on a small, fixed sample of rank-one expert trellises."""
import hashlib
import json
import struct
import subprocess
from pathlib import Path

files = list(Path('/home/nash/deepseek-1017-data/rank-cache').glob('rank1of2-*.bin'))
assert len(files) == 1
with files[0].open('rb') as f:
    end = f.seek(-16, 2)
    at, magic = struct.unpack('<Q8s', f.read(16))
    assert magic == b'TFDSRK01' and 0 < end-at < 128*1024*1024
    f.seek(at)
    index = json.loads(f.read(end-at))
    chosen = {f'layers.{l}.ffn.experts.{e}.{w}' for l in (0, 12, 25, 39)
              for e in (0, 127, 255, 383) for w in ('w1','w3','w2')}
    rows = []
    chunks = []
    for key, dtype, shape, offset, length in index:
        if not key.endswith('|tr') or key.split('|')[0] not in chosen:
            continue
        n = min(length, 256*1024)
        f.seek(offset+(length-n)//2)
        buf = f.read(n)
        assert len(buf) == n and n % 2 == 0
        row = {'key':key,'bytes':n,'sha256':hashlib.sha256(buf).hexdigest()}
        for level, shuffle in [(1,False),(9,False),(9,True)]:
            b = buf[::2] + buf[1::2] if shuffle else buf
            compressed = subprocess.run(['zstd','--single-thread','-q',f'-{level}','-c'],input=b,capture_output=True,check=True).stdout
            back = subprocess.run(['zstd','-qd','-c'],input=compressed,capture_output=True,check=True).stdout
            if shuffle:
                original = bytearray(n)
                original[::2], original[1::2] = back[:n//2],back[n//2:]
                back = original
            assert back == buf
            row[f'zstd{level}' + ('_byte_shuffle' if shuffle else '')] = len(compressed)
        rows.append(row)
        chunks.append(buf)
assert len(rows) == len(chosen) == 48
sizes = {k:sum(row[k] for row in rows) for k in ('bytes','zstd1','zstd9','zstd9_byte_shuffle')}
all_bytes = b''.join(chunks)
joint = subprocess.run(['zstd','--single-thread','-q','-9','--long=24','-c'],
                       input=all_bytes,capture_output=True,check=True).stdout
assert subprocess.run(['zstd','-qd','-c'],input=joint,capture_output=True,check=True).stdout == all_bytes
sizes['joint_zstd9'] = len(joint)
print(json.dumps(dict(file=files[0].name, samples=rows, totals=sizes, ratio={k:n/sizes['bytes'] for k,n in sizes.items() if k!='bytes'})))
