"""Probe the frozen target's own output head after different layer depths, preserving live model state."""
from pathlib import Path
import difflib,subprocess,tempfile

r=Path(__file__).parent
parent=Path('runs/spark-code-019/prefix/trace.patch').read_text()
name='zig/src/families/dsv41/model.zig'
a=parent.index('--- a/'+name+'\n');b=parent.index('\n--- a/',a)+1
base=(Path('runs/spark-code-001/upstream')/name).read_text()
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/name;path.parent.mkdir(parents=True);path.write_text(base)
    subprocess.run(['/usr/bin/git','apply','-'],cwd=tmp,input=parent[a:b],text=True,check=True)
    model=path.read_text()
i=model.index('    pub fn fillGroup(');j=model.index("    /// The prompt's logits",i)
body=model[i:j]
def replace(a,b):
    global body
    assert body.count(a)==1,a
    body=body.replace(a,b)
replace('        var routed:', '''        const probe_h = try arena.take(total * c.hc * c.hidden * 2);
        var routed:''')
point='''                prompt.endLayer(ch);
            }'''
replace(point,point+'''
            const depth = li + 1;
            if (depth == 4 or depth == 8 or depth == 16 or depth == 24 or depth == 32 or depth == 36 or depth == c.layers) {
                for (states, inputs, 0..) |*state, input, slot| {
                    var probe = state.ch;
                    const stride = c.hc * c.hidden * 2;
                    try e.ops.copyRows(e.s, probe.h, stride, probe_h, stride, stride, probe.n);
                    probe.h = probe_h;
                    // Apply the complete rank-major pending MoE contribution on private storage.
                    try prompt.head(e, &probe);
                    const first = std.mem.indexOfScalar(i32, input.seq, 128822) orelse return error.BadChunk;
                    if (first < probe.start) return error.BadChunk;
                    for (first..input.seq.len) |at| {
                        probe.n = at - probe.start + 1;
                        try prompt.head(e, &probe);
                        const scores = try m.promptLogitsHost();
                        var top: usize = 0;
                        var second: usize = 1;
                        if (scores[1] > scores[0]) { top=1; second=0; }
                        for (scores[2..], 2..) |score, token| {
                            if (score > scores[top]) { second=top; top=token; }
                            else if (score > scores[second]) second=token;
                        }
                        std.debug.print("{{\\"exit_depth\\":{d},\\"slot\\":{d},\\"offset\\":{d},\\"token\\":{d},\\"margin\\":{d:.6}}}\\n", .{depth,slot,at-first,top,scores[top]-scores[second]});
                    }
                }
            }''')
new=model[:i]+body+model[j:]
delta=''.join(difflib.unified_diff(base.splitlines(True),new.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
(r/'trace.patch').write_text(parent[:a]+delta+parent[b:])
