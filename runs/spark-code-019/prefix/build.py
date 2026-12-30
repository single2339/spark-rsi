"""Retain the drafter's normal replay window while checking earlier rows with the target head."""
import difflib
import subprocess
import tempfile
from pathlib import Path

r=Path(__file__).parent
name='zig/src/families/dsv41/model.zig'
base=(Path('runs/spark-code-001/upstream')/name).read_text()
patch=Path('runs/spark-code-016/trace.patch').read_text()
i=patch.index('--- a/'+name+'\n')
j=patch.index('\n--- a/',i)+1
with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/name
    f.parent.mkdir(parents=True)
    f.write_text(base)
    subprocess.run(['/usr/bin/git','apply','-'],cwd=tmp,input=patch[i:j],text=True,check=True)
    model=f.read_text()
i0=model.index('    pub fn fillGroup(')
a=model.index('                for (0..c.dspark_taps.slice().len)',i0)
b=model.index('            }',a)
assert 'dr.absorb(' in model[a:b]
model=model[:a]+'''                const keep = @min(ch.n, c.window);
                const skip = ch.n - keep;
                for (0..c.dspark_taps.slice().len) |j| {
                    const src = prompt.tapRows(e, ch, j) + skip * dw * 2;
                    try e.ops.copyRows(e.s, src, dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, keep);
                }
                try dr.absorb(e, ch, &m.dpool.?, input.slot, dr.at, keep, ch.start + skip);
'''+model[b:]
change=''.join(difflib.unified_diff(base.splitlines(True),model.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
(r/'trace.patch').write_text(patch[:i]+change+patch[j:])
builder=Path('runs/spark-code-009/build-trace.py')
exec(compile(builder.read_text(),str(builder),'exec'),{'__file__':__file__})
