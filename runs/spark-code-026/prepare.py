import json,hashlib,difflib
from pathlib import Path
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json
r=Path(__file__).parent
file="zig/src/families/dsv41/model.zig"
src=(Path("runs/spark-code-024/parent-src")/file).read_text()
lo=src.index("    pub fn fillGroup(");hi=src.index("    /// The prompt",lo)
body=src[lo:hi]
def replace(a,b):
    global body
    assert body.count(a)==1,a
    body=body.replace(a,b)
replace("        for (0..c.layers) |li| {","        var tail_only = false;\n        for (0..c.layers) |li| {")
replace("            if (rows >= exl3_experts.exact_rows) {", """            const min_rows = exl3_experts.exact_rows;
            tail_only = li + 1 == c.layers and rows >= min_rows and inputs.len <= min_rows and m.ch.cap >= min_rows;
            if (tail_only) {
                // Only these rows reach the language head. KV and draft taps already cover the full prompt.
                const packed_fields = [_]u64{ m.ch.x, m.ch.pick, m.ch.wts };
                const strides = [_]usize{ c.hidden * 2, e.slots() * 4, e.slots() * 4 };
                for (routed[0..inputs.len], 0..) |g, j| {
                    const fields = [_]u64{ g.x, g.pick, g.wts };
                    for (packed_fields, fields, strides) |dst, src, stride| {
                        try e.s.d.check(e.s.d.api.cuMemcpyDtoDAsync_v2(dst + j * stride, src + (g.rows - 1) * stride, stride, e.s.handle), "pack final row");
                    }
                }
                // Reuse the exact prompt kernel with initialized padding. Only the real rows are gathered.
                var ready = inputs.len;
                while (ready < min_rows) {
                    const count = @min(ready, min_rows - ready);
                    for (packed_fields, strides) |dst, stride| {
                        try e.s.d.check(e.s.d.api.cuMemcpyDtoDAsync_v2(dst + ready * stride, dst, count * stride, e.s.handle), "pad final rows");
                    }
                    ready += count;
                }
                try exl3_experts.prompt(e.ex, e.s, e.w.layers[li].experts, m.ch.xs, m.ch.x, c.hidden, m.ch.pick, m.ch.wts, m.ch.pm, min_rows, c.swiglu_limit);
            } else if (rows >= min_rows) {""")
replace("""                for (states) |*state| {
                    const ch = &state.ch;
                    try prompt.gather(e, ch, ch.pm, ch.gm);""","""                for (states, 0..) |*state, j| {
                    const ch = &state.ch;
                    if (tail_only) {
                        try e.comm.allGather(m.ch.pm + j * c.hidden * 4, ch.gm, c.hidden, .f32, e.s);
                    } else try prompt.gather(e, ch, ch.pm, ch.gm);""")
replace("            try prompt.head(e, ch);","""            if (tail_only) {
                var tail = ch.*;
                const last = ch.n - 1;
                tail.n = 1;
                tail.h += last * c.hc * c.hidden * 2;
                tail.pre += last * c.hc * 4;
                tail.post += last * c.hc * 4;
                tail.comb += last * c.hc * c.hc * 4;
                try prompt.head(e, &tail);
            } else try prompt.head(e, ch);""")
edit=r/'edit';edit.mkdir(exist_ok=True)
changed=src[:lo]+body+src[hi:]
(edit/'candidate.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),changed.splitlines(True),'a/'+file,'b/'+file)))
prop=json.loads((r/'proposal.json').read_text())
write_json(edit/'proposal.json',dict(file=file,source_sha256=hashlib.sha256(src.encode()).hexdigest(),phase='final-layer-expert-rows',hypothesis=prop['hypothesis']))
compose_patch(Path('domains/spark/patches/grouped-gather-adaptive-draft'),edit,Path('runs/spark-code-001/upstream'),r/'service')
