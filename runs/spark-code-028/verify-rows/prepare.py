"""Log row identities where both TP ranks form the native verifier input."""
from pathlib import Path
import json,difflib
r=Path(__file__).parent;base=Path('runs/spark-code-024/parent-src');up=Path('runs/spark-code-001/upstream')
meta=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())
src={f:(base/f).read_text() for f in meta['source_files']}
f='zig/src/families/dsv41/lanes.zig'
s=src[f]
mark='            @memcpy(seq.items[w.start..], w.ids);'
assert s.count(mark)==1
s=s.replace(mark,mark+'''
            for (w.ids,0..) |tok,j| {
                std.debug.print("{{\\"verify_slot\\":{d},\\"base\\":{d},\\"begin\\":{d},\\"pos\\":{d},\\"token\\":{d}}}\\n",.{w.slot,w.base,w.start,w.start+j,tok});
            }''')
mark='''        _ = ptr;
        for (windows, paths) |_, path| {
            if (path.len == 0)'''
assert s.count(mark)==1
src[f]=s.replace(mark,'''        const self=of(ptr);
        for (windows, paths) |w, path| {
            const state=self.streams.getPtr(w.stream) orelse return error.UnknownStream;
            std.debug.print("{{\\"kept_slot\\":{d},\\"base\\":{d},\\"length\\":{d}}}\\n",.{state.slot,state.base,path.len});
            if (path.len == 0)''')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/f).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f,s in src.items()))
s=(r.parent/'clock/build.py').read_text()
i=s.index('    dest=work+');j=s.index('    build =',i)
(r/'build.py').write_text(s[:i]+s[j:])
