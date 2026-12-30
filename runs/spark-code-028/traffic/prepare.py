"""Use the retired research oracle's measured route masks and rank-cache extents."""
from pathlib import Path
import base64,difflib,json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
access=read('runs/spark-code-026/access.json')
assert access['ranks_agree'] and len(access['ideal'])==40
traffic=read('runs/spark-code-026/traffic.json')
dense=[[sum(li.values()) for li in rank['layers']] for rank in traffic['ranks']]
assert dense[0]==dense[1] and len(dense[0])==40
masks=[list(base64.b64decode(x['mask'])) for x in access['ideal']]
assert all(len(m)==49 for m in masks)
def vec(v):return '.{'+','.join(map(str,v))+'}'
probe=(r/'read.zig').read_text().replace('TRAFFIC_MASKS','[40][49]u8'+vec(map(vec,masks))[1:]).replace('EXPERT_BYTES','[40]u64'+vec(x['bytes'] for x in access['ideal'])[1:]).replace('DENSE_BYTES','[40]u64'+vec(dense[0])[1:])
base=Path('runs/spark-code-024/parent-src');u=Path('runs/spark-code-001/upstream')
src={f:(base/f).read_text() for f in read('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json')['source_files']}
m='zig/src/families/dsv41/model.zig'
mark='pub const Model = struct {'
assert src[m].count(mark)==1
src[m]=src[m].replace(mark,probe+'\n'+mark)
mark='        const Group = struct { ch: prompt.Chunk,'
assert src[m].count(mark)==1
src[m]=src[m].replace(mark,'        try scanOracleTraffic(e,m.gpa);\n'+mark)
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((u/f).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f,s in src.items()))
