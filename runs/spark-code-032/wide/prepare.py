"""Isolated verification executable. Oracle fields are never accepted by service binaries."""
from pathlib import Path
import difflib,json,subprocess,tempfile
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream')
fam='zig/src/families/dsv41/';core='zig/src/core/lanes/'
names=[*json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files'],*(core+f+'.zig' for f in ('engine','stream','windows'))]
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    for n in names:
        p=base/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=base,input=Path('runs/spark-code-031/clock/trace.patch').read_bytes(),check=True)
    src={n:(base/n).read_text() for n in names}
def edit(f,a,b):
    assert src[f].count(a)==1,(f,a)
    src[f]=src[f].replace(a,b)
l=fam+'lanes_main.zig'
edit(l,'    name: []const u8 = "",','    name: []const u8 = "",\n    oracle: []const u32,\n    oracle_cap: usize,')
edit(l,'    const par = parallel','    o.round_rows=48;\n    const par = parallel')
edit(l,'    const arms=[_]i64{2,3,2,3,3,2,3,2,2,3};','    var step_sum:u64=0;')
edit(l,'            cfg.k.draft_slack=arms[admitted/4];','            step_sum=0;')
edit(l,'            batch[admitted - first] = &j.stream;', '''            if (r.oracle.len<2 or r.oracle[r.oracle.len-1]!=eos[0] or (r.oracle_cap!=20 and r.oracle_cap!=48)) return error.OracleData;
            j.stream.oracle=r.oracle;
            j.stream.oracle_cap=r.oracle_cap;
            batch[admitted - first] = &j.stream;''')
edit(l,'        step_ns += step_end - s0;','        step_ns += step_end - s0;\n        step_sum+=step_end-s0;')
edit(l,r'\"slack\":{d}',r'\"verify_ns\":{d}');edit(l,'finished/4,core.rule.k.draft_slack','finished/4,step_sum')
s=core+'stream.zig';edit(s,'pub const Stream = struct {','pub const Stream = struct {\n    oracle: []const u32=&.{},\n    oracle_cap: usize=0,')
w=core+'windows.zig'
a='    return p;\n}\n\n/// Suffix-match branches'
edit(w,a,'''    if (s.oracle.len!=0) {
        const offset:usize=@intCast(s.cache_len-s.prompt_len);
        if (offset+1>=s.oracle.len or s.pending.?!=s.oracle[offset]) return error.OraclePendingMismatch;
        const width:usize=if (s.oracle_cap==20) 9 else 48;
        const end=@min(s.oracle.len-1,offset+width); // Never feed EOS. The target must actually predict it.
        p.kind=.copy;
        p.held=0;
        p.tokens=s.oracle[offset+1..end];
        p.parents=null;
    }
'''+a)
e=core+'engine.zig'
edit(e,'        try win.allocate(e, plans);','''        if (entries[0].oracle.len==0) {
            try win.allocate(e,plans);
        } else {
            const cap=entries[0].oracle_cap;
            var take:[4]usize=@splat(0);
            var budget=cap-plans.len;
            while (budget>0) {
                var changed=false;
                for (plans,0..) |p,j| if (budget>0 and take[j]<p.tokens.len) {
                    take[j]+=1;budget-=1;changed=true;
                };
                if (!changed) break;
            }
            for (plans,0..) |*p,j| p.tokens=p.tokens[0..take[j]];
        }''')
f=fam+'lanes.zig';edit(f,'            if (rows > window_rows) return error.WindowTooWide;', '            if (rows > (if (w.stream.oracle.len>0) @as(usize,max_rows) else @as(usize,window_rows))) return error.WindowTooWide;')
a='        try m.verify(rows, self.built.absorb[0..windows.len]);'
edit(f,a,r'''        if (windows[0].stream.oracle.len>0) std.debug.print("{{\"wide_verify_rows\":{d},\"first\":\"{s}\"}}\n", .{rows.ids.len,windows[0].stream.id});
'''+a)
f=fam+'tri_norm.zig'
edit(f,'if (rows > 16 and rows <= 24 and k == 5120)', 'if (rows > 16 and rows <= 48 and k == 5120)')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(src)))
