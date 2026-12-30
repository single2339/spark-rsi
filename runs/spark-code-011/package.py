from pathlib import Path
import hashlib,json,tempfile,subprocess,difflib
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
prev=Path('runs/spark-code-006/wide-service')
f='zig/src/families/dsv41/tri_norm.zig'
diff=(prev/'candidate.patch').read_bytes()
assert hashlib.sha256(diff).hexdigest()==read(prev/'proposal.json')['patch_sha256']
marker=('--- a/'+f+'\n').encode()
assert diff.count(marker)==1
child=r/'projection';child.mkdir(exist_ok=True)
original=(Path('runs/spark-code-001/upstream')/f).read_text()
with tempfile.TemporaryDirectory() as d:
    source=Path(d)/f;source.parent.mkdir(parents=True);source.write_text(original)
    subprocess.run(['/usr/bin/git','apply','-'],cwd=d,input=marker+diff.split(marker,1)[1],check=True)
    before='        const kc0 = try rowmmGate'
    s=source.read_text()
    assert s.count(before)==1
    s=s.replace(before, '        const Notice = struct { var seen = false; };\n        if (!Notice.seen and n == 384) {\n            std.debug.print("rsi target rows={d} experts={d}\\n", .{rows,n});\n            Notice.seen = true;\n        }\n'+before)
delta=''.join(difflib.unified_diff(original.splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f))
(child/'candidate.patch').write_text(delta)
write_json(child/'proposal.json',dict(file=f,source_sha256=read(prev/'proposal.json')['source_files'][f],
    phase='joint-draft-verify',hypothesis=read(r/'proposal.json')['hypothesis']))
compose_patch(Path('runs/spark-code-010/service'),child,Path('runs/spark-code-001/upstream'),r/'service')
