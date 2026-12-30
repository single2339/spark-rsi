"""Add the tested reader to the retained 023 package; preserve all other files."""
import difflib,hashlib,json,subprocess,tempfile
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
package=Path('domains/spark/patches/grouped-gather-adaptive-draft')
meta=json.loads((package/'proposal.json').read_text())
target='zig/src/families/dsv41/prompt.zig'
raw={n:(up/n).read_text() for n in meta['source_files']}
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(a)).encode()
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    for n,src in raw.items():
        p=base/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(src)
    subprocess.run(['git','apply','-'],cwd=base,check=True,input=(package/'candidate.patch').read_bytes())
    parent={n:(base/n).read_text() for n in raw}
src=parent.copy()
s=src[target];mark='fn promptGather(aio:'
assert s.count(mark)==1
helper=(r/'compact.zig').read_text().replace('fn compactGather(','fn promptGather(')
helper=helper.replace('    try nativeGather(aio, two, t, unique', '''    if (!compact_seen.swap(true, .monotonic)) std.debug.print("dsv41 compact Engram rows={d} unique={d}\\n", .{ids.len,n});
    try nativeGather(aio, two, t, unique''')
src[target]=s.replace(mark,'fn nativeGather(aio:')+'\nvar compact_seen=std.atomic.Value(bool).init(false);\n'+helper
out=r/'service';out.mkdir(exist_ok=True)
inc=diff(parent,src);patch=diff(raw,src)
digest=lambda x:hashlib.sha256(x).hexdigest()
(out/'increment.patch').write_bytes(inc);(out/'candidate.patch').write_bytes(patch)
write_json(out/'proposal.json',{**meta,'target':'engram-compact-reads','patch_sha256':digest(patch),'child_sha256':digest(inc),'parent_sha256':meta['patch_sha256'],'hypothesis':json.loads((r/'proposal.json').read_text())['hypothesis']})
