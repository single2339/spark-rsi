from pathlib import Path
import difflib,json,hashlib,subprocess,tempfile
from spark_rsi.evolve import write_json
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream');base=Path('runs/spark-code-024/parent-src')
read=lambda p:json.loads(Path(p).read_text());meta=read('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json')
f='zig/src/families/dsv41/lanes.zig';b='zig/src/core/lanes/backend.zig';w='zig/src/core/lanes/windows.zig'
parent={n:(base/n).read_text() for n in meta['source_files']};parent[w]=(up/w).read_text()
raw={n:(up/n).read_text() for n in parent};src=parent.copy()
def once(n,a,b):assert src[n].count(a)==1,a;src[n]=src[n].replace(a,b)
obj=read(r/'reviewed.json')
mark='    /// The chance that each held draft lands'
method='    fn stopBoundedDraft(ptr: *anyopaque, s: *lanes.Stream, requested: u32) u32 {\n'+'\n'.join('        '+l for l in obj['body'].splitlines())+'\n    }\n\n'
once(f,mark,method+mark)
mark='            .probabilities = probabilitiesFn,'
once(f,mark,mark+'\n            .held_limit = stopBoundedDraft,')
mark="        /// A tree head's held drafts"
once(b,mark,'        /// Cap an opaque linear draft before allocating verifier rows.\n        held_limit: ?*const fn (*anyopaque, *Stream, u32) u32 = null,\n'+mark)
mark='                p.held = q.count;'
once(w,mark,mark+'''
                if (q.parents == null and s.lanes == null) {
                    if (e.backend.vtable.held_limit) |limit| p.held = @min(q.count, limit(e.backend.ptr, s, q.count));
                }''')
def diff(a,b):return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(a)).encode()
digest=lambda v:hashlib.sha256(v).hexdigest()
inc=diff(parent,src);out=r/'service';out.mkdir(exist_ok=True);patch=diff(raw,src)
(out/'increment.patch').write_bytes(inc);(out/'candidate.patch').write_bytes(patch)
write_json(out/'proposal.json',{**meta,'source_files':{n:digest(raw[n].encode()) for n in src if raw[n]!=src[n]},'target':'stop-bounded-drafts','hypothesis':obj['hypothesis'],'patch_sha256':digest(patch),'child_sha256':digest(inc),'parent_sha256':meta['patch_sha256']})
t=r/'candidate-trace';t.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
 for n,txt in raw.items():
    file=Path(tmp)/n;file.parent.mkdir(parents=True,exist_ok=True);file.write_text(txt)
 subprocess.run(['git','apply','-'],cwd=tmp,check=True,input=(r/'trace/trace.patch').read_bytes())
 inst={n:(Path(tmp)/n).read_text() for n in raw}
 for n in (w,b):
    assert inst[n]==parent[n]
    inst[n]=src[n]
 for anchor,repl in [('    /// The chance that each held draft lands',method+'    /// The chance that each held draft lands'),('            .probabilities = probabilitiesFn,','            .probabilities = probabilitiesFn,\n            .held_limit = stopBoundedDraft,')]:
    assert inst[f].count(anchor)==1;inst[f]=inst[f].replace(anchor,repl)
 (t/'trace.patch').write_bytes(diff(raw,inst))
for n in ['run.py','build.py']:(t/n).write_text((r/'trace'/n).read_text())
