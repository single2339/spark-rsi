"""Freeze the exact <=128-row fused branch selected on training and remove activation copies."""
import json,hashlib,difflib
from pathlib import Path

r=Path(__file__).parent
p=Path('runs/spark-code-009/parent-src')
u=Path('runs/spark-code-001/upstream')
m=json.loads(Path('domains/spark/patches/grouped-prefill-coalesce/proposal.json').read_text())
evidence=json.loads((r/'train/summary.json').read_text())
assert evidence['selected']==3 and all(a['3']['projection_ms']<a['0']['ms'] for a in evidence['ranks'].values())
before={f:(p/f).read_text() for f in m['source_files']}
src=before.copy()
def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
f='zig/src/families/dsv41/prompt.zig';s=src[f]
a=s.index('pub fn attention('); b=s.index('    const lay',a)
sig=s[a:b]
s=s[:a]+'''pub const QueryView = struct { qa: u64, kv: u64 };

pub fn projectShortInputs(e: *const Engine, ch: *const Chunk, li: usize, rows: usize, x: u64, q: QueryView) !void {
    const lay = e.w.layers[li];
    try grouped(e, ch, rows, &.{ lay.wq_a, lay.wkv }, &.{ x, x }, &.{ e.c.hidden, e.c.hidden },
        &.{ q.qa, q.kv }, &.{ lay.wq_a.n, e.c.head_dim }, &.{ .bf16, .bf16 });
}

'''+sig+'''    return attentionWithQuery(e, ch, cs, sh, li, ring, floor, kv_done, null);
}
'''+sig.replace('fn attention(', 'fn attentionWithQuery(').replace('kv_done: bool)', 'kv_done: bool, prepared: ?QueryView)')+s[b:]
a=s.index('    // attn_in: wq_a');b=s.index('    try mm(e, ch, lay.wq_b',a)
region=s[a:b]
line=region.index('    try tri_basic.rmsnorm')
region='    const q = prepared orelse QueryView{ .qa = ch.qa, .kv = ch.y };\n'+region[:region.index('    if (n > 128)')]+'''    if (prepared == null) {
        if (n > 128) {
            try mm(e, ch, lay.wq_a, ch.x, c.hidden, q.qa, .bf16, lay.wq_a.n);
            try mm(e, ch, lay.wkv, ch.x, c.hidden, q.kv, .bf16, hd);
        } else try projectShortInputs(e, ch, li, n, ch.x, q);
    }
'''+region[line:].replace('ch.qa,','q.qa,')
s=s[:a]+region+s[b:]
a=s.index('    // the window keys:',a);b=s.index('    var comp:',a)
s=s[:a]+s[a:b].replace('kvNormRope(e.t, ch.y,','kvNormRope(e.t, q.kv,')+s[b:]
src[f]=s
f='zig/src/families/dsv41/model.zig'
s=src[f];a=s.index('    pub fn fillGroup(');prefix=s[:a];body=s[a:]
body=rep(body,'        var routed:', '''        const group_x = try arena.take(total * c.hidden * 2);
        var max_q: usize = 0;
        for (e.w.layers) |layer| max_q = @max(max_q, layer.wq_a.n);
        const group_q = try arena.take(total * max_q * 2);
        const group_kv = try arena.take(total * c.head_dim * 2);
        var offset: usize = 0;
        var routed:''')
body=rep(body,'            ch.x = try arena.take(n * c.hidden * 2);', '''            ch.x = group_x + offset * c.hidden * 2;
            offset += n;''')
a=body.index('            var rows: usize = 0;');b=body.index('                try prompt.attention',a)
prep=body[a:b].replace('            for (inputs, states, 0..) |input, *state, j| {','            for (inputs, states) |input, *state| {')
prep=rep(prep,'                if (e.w.layers[li].engram_wkv', '''                ch.x = group_x + rows * c.hidden * 2;
                rows += ch.n;
                if (e.w.layers[li].engram_wkv''')
c=body.index('            if (rows >= exl3_experts.exact_rows)',b)
finish=body[b:c]
finish=finish.replace('try prompt.attention(e, ch,','try prompt.attentionWithQuery(e, ch,').replace('li == c.layers / 2);','li == c.layers / 2, query);').replace('                rows += ch.n;','                pos += ch.n;')
finish=''.join('    '+l for l in finish.splitlines(True))
body=body[:a]+prep+'''            }
            var first: usize = 0;
            var pos: usize = 0;
            const qw = e.w.layers[li].wq_a.n;
            while (first < states.len) {
                var last = first + 1;
                var n = states[first].ch.n;
                while (last < states.len and e.world == 2 and c.hidden == 5120 and n + states[last].ch.n <= 128) : (last += 1) n += states[last].ch.n;
                const combined = last > first + 1;
                if (combined) {
                    try prompt.projectShortInputs(e, &m.ch, li, n, states[first].ch.x, .{ .qa = group_q + pos * qw * 2, .kv = group_kv + pos * c.head_dim * 2 });
                    if (!packed_query_seen.swap(true, .monotonic)) std.debug.print("dsv41 packed query streams={d} rows={d}\\n", .{ last-first, n });
                }
                for (first..last) |j| {
                    const input = inputs[j];
                    const state = &states[j];
                    const ch = &state.ch;
                    const replay = input.seq.len -| c.window;
                    const query: ?prompt.QueryView = if (combined) .{ .qa = group_q + pos * qw * 2, .kv = group_kv + pos * c.head_dim * 2 } else null;
'''+finish+'''                first = last;
            }
'''+body[c:]
# Prepare each bin immediately before consuming it. A singleton retains the native execution order.
a=body.index('            for (inputs, states) |input, *state| {',body.index('            var rows: usize = 0;'))
b=body.index('            var first: usize',a)
prep=body[a:b].replace('for (inputs, states)', 'for (inputs[first..last], states[first..last])')
body=body[:a]+body[b:]
body=rep(body,'            var pos: usize = 0;','')
body=rep(body,'                var n = states[first].ch.n;', '''                const cut = li == c.layers / 2;
                var n = if (cut) @min(inputs[first].seq.len, c.window) else states[first].ch.n;''')
body=rep(body,'                while (last < states.len and e.world == 2 and c.hidden == 5120 and n + states[last].ch.n <= 128) : (last += 1) n += states[last].ch.n;', '''                while (last < states.len and e.world == 2 and c.hidden == 5120) : (last += 1) {
                    const more = if (cut) @min(inputs[last].seq.len, c.window) else states[last].ch.n;
                    if (n + more > 128) break;
                    n += more;
                }
                var pos = rows;
'''+''.join('    '+line for line in prep.splitlines(True)).rstrip())
src[f]=prefix+'    var packed_query_seen = std.atomic.Value(bool).init(false);\n\n'+body
def delta(original):
    return ''.join(''.join(difflib.unified_diff(original[f].splitlines(True),src[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in sorted(src)).encode()
out=r/'service';out.mkdir(exist_ok=True)
full=delta({f:(u/f).read_text() for f in src});increment=delta(before)
(out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(increment)
sha=lambda b:hashlib.sha256(b).hexdigest()
(out/'proposal.json').write_text(json.dumps({**m,'target':'packed-query-input','hypothesis':'Batch independent short-stream wq_a and wkv on adjacent activations with the existing fused exact kernel.','parent_sha256':m['patch_sha256'],'patch_sha256':sha(full),'child_sha256':sha(increment),'training':'runs/spark-code-020/train/summary.json'},indent=2)+'\n')
