"""Build a lane-only verifier diagnostic on top of the frozen 035 source."""
import difflib
import hashlib
import json
from pathlib import Path

r = Path(__file__).parent
up = Path('runs/spark-code-001/upstream')
parent = Path('runs/spark-code-038/parent-source')
meta = json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
src = {n:(parent/n).read_text() for n in meta['source_files']}
def diff():
    return ''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(src))
assert hashlib.sha256(diff().encode()).hexdigest()==meta['patch_sha256']
def edit(n,old,new):
    if n not in src: src[n]=(up/n).read_text()
    assert src[n].count(old)==1,(n,old)
    src[n]=src[n].replace(old,new)
f='zig/src/families/dsv41/lanes_main.zig'
edit(f,'    name: []const u8 = "",','    name: []const u8 = "",\n    oracle: []const u32 = &.{},\n    width: usize = 0,')
edit(f,'            batch[admitted - first] = &j.stream;', '''            if (par != 1 or r.width > 9) return error.BadDiagnostic;
            if (r.width > 0 and (r.oracle.len < 2 or r.oracle[r.oracle.len-1] != eos[0])) return error.BadDiagnostic;
            j.stream.oracle = r.oracle;
            j.stream.width = r.width;
            step_ns = 0;
            batch[admitted - first] = &j.stream;''')
edit(f,'            const reply = j.stream.emitted();','''            std.debug.print("{{\\"verify_ns\\":{d},\\"name\\":\\"{s}\\"}}\\n", .{step_ns,j.req.name});
            const reply = j.stream.emitted();''')
c='zig/src/core/lanes/'
edit(c+'stream.zig','pub const Stream = struct {','pub const Stream = struct {\n    oracle: []const u32 = &.{},\n    width: usize = 0,')
a='    return p;\n}\n\n/// Suffix-match branches'
edit(c+'windows.zig',a,'''    if (s.width > 0) {
        const at:usize=@intCast(s.cache_len-s.prompt_len);
        if (at+1>=s.oracle.len or s.pending.? != s.oracle[at]) return error.DiagnosticPrefixMismatch;
        p.kind=.copy;
        p.held=0;
        p.tokens=s.oracle[at+1..@min(s.oracle.len-1,at+s.width)];
        p.parents=null;
    }
'''+a)
edit(c+'engine.zig','        try win.allocate(e, plans);','        if (entries.len != 1 or entries[0].width == 0) try win.allocate(e, plans);')
(r/'trace.patch').write_text(diff())
