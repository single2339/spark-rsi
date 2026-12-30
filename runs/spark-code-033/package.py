import difflib,hashlib,json,subprocess,tempfile
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent; up=Path('runs/spark-code-001/upstream');pkg=Path('domains/spark/patches/grouped-gather-adaptive-draft')
read=lambda p:json.loads(p.read_text())
meta=read(pkg/'proposal.json');raw={n:(up/n).read_text() for n in meta['source_files']}
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n,s in raw.items():
        p=root/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s)
    subprocess.run(['git','apply','-'],cwd=root,input=(pkg/'candidate.patch').read_bytes(),check=True)
    parent={n:(root/n).read_text() for n in raw}
src=parent.copy()
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(a)).encode()
f='zig/src/families/dsv41/prompt.zig'
s=src[f]
start=s.index('pub fn attention('); body=s.index('    const lay =',start)
sig=s[start:body]
a=s.index('    // attn_in: wq_a',body);b=s.index('    try mm(e, ch, lay.wq_b,',a);c=s.index('    try tri_norm.ropeHeads',b)
prefix='''pub fn prepareQueryInput(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const hd = c.head_dim;
'''+s[a:b]+'''}

pub fn projectQueryRows(e: *const Engine, ch: *Chunk, li: usize, rows: usize) !void {
    const lay = e.w.layers[li];
    try mmRows(e, ch, rows, lay.wq_b, ch.qr, lay.wq_a.n, ch.q, .bf16, e.heads() * e.c.head_dim);
}

'''
src[f]=s[:start]+sig+'''    try prepareQueryInput(e, ch, li);
    try projectQueryRows(e, ch, li, ch.n);
    try attentionFromQuery(e, ch, cs, sh, li, ring, floor, kv_done);
}

'''+prefix+sig.replace('pub fn attention(','pub fn attentionFromQuery(')+s[body:a]+s[c:]
f='zig/src/families/dsv41/model.zig';s=src[f];a=s.index('    pub fn fillGroup(');b=s.index('\n    }',a);block=s[a:b]
key='        var routed:'
block=change(block,key,'''        const merge_queries = e.world == 2 and e.two == null and c.hidden == 5120;
        const qr_width = e.w.layers[0].wq_a.n;
        const q_width = e.heads() * c.head_dim;
        const qb_rows = if (merge_queries) @min(total, 128) else 0;
        const qb_input = if (merge_queries) try arena.take(qb_rows * qr_width * 2) else 0;
        const qb_output = if (merge_queries) try arena.take(qb_rows * q_width * 2) else 0;
        const qb_kv = if (merge_queries) try arena.take(qb_rows * c.head_dim * 2) else 0;
'''+key)
start=block.index('            for (inputs, states, 0..) |input, *state, j| {')
end=block.index('            if (rows >= exl3_experts.exact_rows)',start)
body=block[start:end]
first=body.index('                const ch =');att=body.index('                try prompt.attention(e, ch,');after=body.index('                try prompt.gather',att)
prep=body[first:att]
remaining=body[after:body.rindex('            }')]
# Staging preserves the original per-stream y/qr/q pointers whenever there is a single stream in this subgroup.
new='''            var first: usize = 0;
            while (first < inputs.len) {
                var stop = first + 1;
                var group_rows = if (li == c.layers / 2) @min(states[first].ch.n, c.window) else states[first].ch.n;
                while (merge_queries and stop < inputs.len) : (stop += 1) {
                    const n = if (li == c.layers / 2) @min(states[stop].ch.n, c.window) else states[stop].ch.n;
                    if (group_rows + n > qb_rows) break;
                    group_rows += n;
                }
                const merged = stop - first > 1;
                var offset: usize = 0;
                for (inputs[first..stop], states[first..stop]) |input, *state| {
'''+''.join('    '+l for l in prep.splitlines(True))+'''                    if (merged) {
                        ch.qr = qb_input + offset * qr_width * 2;
                        ch.q = qb_output + offset * q_width * 2;
                        ch.y = qb_kv + offset * c.head_dim * 2;
                        try prompt.prepareQueryInput(e, ch, li);
                        offset += ch.n;
                    }
                }
                if (merged) {
                    if (offset != group_rows) return error.BadChunk;
                    const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
                    if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true, .monotonic))
                        std.debug.print("rsi grouped prompt wq_b\\n", .{});
                    try prompt.projectQueryRows(e, &states[first].ch, li, group_rows);
                }
                for (inputs[first..stop], states[first..stop], first..) |input, *state, j| {
                    const ch = &state.ch;
                    const replay = input.seq.len -| c.window;
                    if (merged) {
                        try prompt.attentionFromQuery(e, ch, &state.view, &state.shared, li, m.rings[li] + input.slot * e.ringBytes(), if (li >= c.layers / 2) replay else 0, li == c.layers / 2);
                        ch.qr = m.ch.qr;
                        ch.q = m.ch.q;
                        ch.y = m.ch.y;
                    } else {
                        try prompt.attention(e, ch, &state.view, &state.shared, li, m.rings[li] + input.slot * e.ringBytes(), if (li >= c.layers / 2) replay else 0, li == c.layers / 2);
                    }
'''+''.join('    '+l for l in remaining.splitlines(True))+'''                }
                first = stop;
            }
'''
src[f]=s[:a]+block[:start]+new+block[end:]+s[b:]
out=r/'service';out.mkdir(exist_ok=True)
inc=diff(parent,src);patch=diff(raw,src)
(out/'increment.patch').write_bytes(inc);(out/'candidate.patch').write_bytes(patch)
sha=lambda b:hashlib.sha256(b).hexdigest()
write_json(out/'proposal.json',{**meta,'target':'grouped-prompt-wq-b','hypothesis':read(r.with_name('spark-code-032')/'next.json')['mechanism'],'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(patch),'child_sha256':sha(inc)})
