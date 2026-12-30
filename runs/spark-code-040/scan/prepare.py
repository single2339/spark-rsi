import difflib,json
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
p=Path('runs/spark-code-038/parent-source')
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
names=sorted(meta['source_files'])
src={n:(p/n).read_text() for n in names}
m='zig/src/families/dsv41/model.zig'
masks=[]
for parent,split in [('034','train'),('034','independent'),('040','independent')]:
    d=json.loads(Path(f'runs/spark-code-{parent}/joint/{split}/result.json').read_text())
    assert d['ranks']['head']['masks']==d['ranks']['worker']['masks']
    masks.append([[list(int(v).to_bytes(49,'little')) for v in d['ranks']['head']['masks'][str(l)]] for l in range(40)])
def zig(xs):return '.{'+','.join(zig(x) for x in xs)+'}' if isinstance(xs,list) else str(xs)
probe=(r/'probe.zig').read_text().replace('MASKS','[3][40][2][49]u8'+zig(masks)[1:])
key='pub const Model = struct {'
assert src[m].count(key)==1
src[m]=src[m].replace(key,probe+'\n'+key)
key=next(l for l in src[m].splitlines() if l.startswith('    pub fn fillGroup('))
src[m]=src[m].replace(key,key+'\n        const Once = struct { var done = false; };\n        if (!Once.done) { try scanBatch(m); Once.done=true; }')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
