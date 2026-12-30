from pathlib import Path
import difflib,json,hashlib,sys
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import compose_patch
r=Path(__file__).parent;f='zig/src/families/dsv41/lanes.zig';base=Path('runs/spark-code-024/parent-src');up=Path('runs/spark-code-001/upstream')
parent=Path('domains/spark/patches/grouped-gather-adaptive-draft')
obj=json.loads((r/'reviewed.json').read_text())
s=(base/f).read_text()
a='            .probabilities = probabilitiesFn,'
b='    fn probabilitiesFn('
assert s.count(a)==s.count(b)==1
body=obj['body']
method='    fn stopBoundedDraft(ptr: *anyopaque, s: *lanes.Stream, _: std.mem.Allocator) anyerror!?lanes.stream.Held {\n'+'\n'.join('        '+line for line in body.splitlines())+'\n    }\n\n'
# Place the new function before the prior function's documentation.
mark='    /// The chance that each held draft lands'
assert s.count(mark)==1
changed=s.replace(a,a+'\n            .tree = stopBoundedDraft,').replace(mark,method+mark)
inc=''.join(difflib.unified_diff(s.splitlines(True),changed.splitlines(True),fromfile='a/'+f,tofile='b/'+f)).encode()
edit=r/'edit';edit.mkdir()
(edit/'candidate.patch').write_bytes(inc)
sha=lambda v:hashlib.sha256(v).hexdigest()
write_json(edit/'proposal.json',dict(file=f,phase='stop-bounded-drafts',source_sha256=sha(s.encode()),patch_sha256=sha(inc),hypothesis=obj['hypothesis']))
compose_patch(parent,edit,up,r/'service')
(r/'service'/'increment.patch').write_bytes(inc)
# Add the identical input-row instrumentation to the candidate for a two-rank replay.
t=r/'candidate-trace';t.mkdir()
raw=(r/'trace/trace.patch').read_text()
import tempfile,subprocess
with tempfile.TemporaryDirectory() as tmp:
 dest=Path(tmp)/f;dest.parent.mkdir(parents=True);dest.write_text((up/f).read_text())
 subprocess.run(['git','apply','--include='+f,'-'],cwd=tmp,input=raw.encode(),check=True)
 inst=dest.read_text()
 assert inst.count(a)==inst.count(mark)==1
 inst=inst.replace(a,a+'\n            .tree = stopBoundedDraft,').replace(mark,method+mark)
 import re
 header='--- a/'+f+'\n'
 i=raw.index(header);j=raw.find('\n--- a/',i+len(header));j=len(raw) if j<0 else j+1
 patch=''.join(difflib.unified_diff((up/f).read_text().splitlines(True),inst.splitlines(True),fromfile='a/'+f,tofile='b/'+f))
 (t/'trace.patch').write_text(raw[:i]+patch+raw[j:])
(t/'build.py').write_text((r/'trace/build.py').read_text())
(t/'run.py').write_text((r/'trace/run.py').read_text())
