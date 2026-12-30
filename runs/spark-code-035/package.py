"""Build the real grouped first-token path on the current recommended source."""
import difflib,hashlib,json,subprocess,tempfile
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
up=Path('runs/spark-code-001/upstream');pkg=Path('domains/spark/patches/grouped-gather-adaptive-draft');meta=read(pkg/'proposal.json')
raw={n:(up/n).read_text() for n in meta['source_files']}
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n,s in raw.items():
        p=root/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(s)
    subprocess.run(['git','apply','-'],cwd=root,input=(pkg/'candidate.patch').read_bytes(),check=True)
    parent={n:(root/n).read_text() for n in raw}
src=parent.copy()
def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(a)).encode()
fam='zig/src/families/dsv41/'
f=fam+'prompt.zig';s=src[f];i=s.index('pub fn head(e:');j=s.index('    const hl = e.w.head;',i)
pre=s[i:j].replace('pub fn head(e: *const Engine, ch: *Chunk)','pub fn lastHeadInput(e: *const Engine, ch: *Chunk, dest: u64)').replace('e.w.norm, ch.head_x','e.w.norm, dest')
s=s[:i]+pre+'''}

pub fn head(e: *const Engine, ch: *Chunk) !void {
    try lastHeadInput(e, ch, ch.head_x);
    const c = e.c;
'''+s[j:]
start_comment=s.index('/// The head on the chunk')
end_comment=s.index('pub fn lastHeadInput',start_comment)
s=s[:start_comment]+'/// Apply the pending MoE post and normalize the final prompt row into dest.\n'+s[end_comment:]
s=edit(s,'pub fn head(e:','/// Project one final row and gather its vocabulary shards in rank order.\npub fn head(e:')
at='/// A layer\'s end:'
s=edit(s,at,'''/// Project one final row per independent prompt. NCCL concatenates the vocabulary shards rank-first.
pub fn groupedHead(e: *const Engine, ch: *Chunk, rows: usize, input: u64, local: u64, shards: u64, logits: u64) !void {
    const w = e.w.head;
    const vocab = w.n * e.world;
    try mmRows(e, ch, rows, w, input, e.c.hidden, local, .fp32, w.n);
    try e.comm.allGather(local, shards, rows * w.n, .f32, e.s);
    for (0..e.world) |rank| {
        try e.ops.copyRows(e.s, shards + rank * rows * w.n * 4, w.n * 4,
            logits + rank * w.n * 4, vocab * 4, w.n * 4, rows);
    }
    try e.ops.copyRows(e.s, logits + (rows - 1) * vocab * 4, vocab * 4, ch.head_g, vocab * 4, vocab * 4, 1);
}

'''+at);src[f]=s
f=fam+'model.zig';s=src[f];i=s.index('    pub fn fillGroup(');j=s.index('\n    }',i);t=s[i:j]
t=edit(t,'logits: ?[]f32) !void','logits: ?[]f32, grouped_head: bool, first_ids: ?[]u32) !void')
t=edit(t,'        for (inputs, states, 0..) |input, *state, i| {','''        const head_x = if (grouped_head) try arena.take(inputs.len * c.hidden * 2) else 0;
        for (inputs, states, 0..) |input, *state, i| {''')
t=edit(t,'            try prompt.head(e, ch);','''            if (grouped_head) {
                try prompt.lastHeadInput(e, ch, head_x + i * c.hidden * 2);
            } else {
                try prompt.head(e, ch);
            }''')
key='        try m.stream.synchronize();'
t=edit(t,key,'''        if (grouped_head) {
            const rows = inputs.len;
            const local = try arena.take(rows * e.w.head.n * 4);
            const shards = try arena.take(rows * m.vocab * 4);
            const all = try arena.take(rows * m.vocab * 4);
            try prompt.groupedHead(e, &m.ch, rows, head_x, local, shards, all);
            if (first_ids) |ids| {
                if (ids.len != rows) return error.BadChunk;
                try e.ops.argmaxRows(e.s, all, m.vocab, m.vocab, rows, m.amax);
                try m.stream.synchronize();
                try m.ctx.d.check(m.ctx.d.api.cuMemcpyDtoH_v2(ids.ptr, m.amax, rows * 4), "grouped first tokens");
            }
            const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true, .monotonic))
                std.debug.print("rsi grouped prompt head\\n", .{});
        }
'''+key)
src[f]=s[:i]+t+s[j:]
f=fam+'lanes.zig';s=src[f]
s=edit(s,'fill_group = 10 };','fill_group = 10, fill_group_head = 11 };')
s=edit(s,'        if (try self.begin(.fill_group)) {','''        var grouped_head = streams.len <= 4 and m.eng.c.hidden == 5120;
        for (streams) |s| if (s.sampling) |sm| {
            if (!(sm.temperature <= 0)) grouped_head = false;
        };
        if (try self.begin(if (grouped_head) .fill_group_head else .fill_group)) {''')
a=s.index('        const vocab = m.vocab;\n        const logits',s.index('    pub fn prefillGroup('));b=s.index('            lane.prefetched = true;',a)
s=s[:a]+'''        var first_ids: [max_streams]u32 = undefined;
        if (grouped_head) {
            try m.fillGroup(inputs[0..streams.len], null, true, first_ids[0..streams.len]);
        } else {
            const vocab = m.vocab;
            const logits = try self.gpa.alloc(f32, vocab * streams.len);
            defer self.gpa.free(logits);
            try m.fillGroup(inputs[0..streams.len], logits, false, null);
            for (streams, 0..) |s, j|
                first_ids[j] = try draw(logits[j * vocab ..][0..vocab], s.prompt().len, s.sampling);
        }
        for (streams, 0..) |s, j| {
            const lane = self.streams.getPtr(s).?;
            lane.first = self.take(first_ids[j]);
'''+s[b:]
s=edit(s,'            10 => .fill_group,','            10 => .fill_group,\n            11 => .fill_group_head,')
s=edit(s,'            .fill_group => {','            .fill_group, .fill_group_head => {')
s=edit(s,'try m.fillGroup(inputs[0..count], null);','try m.fillGroup(inputs[0..count], null, kind == .fill_group_head, null);')
src[f]=s
out=r/'service';out.mkdir(exist_ok=True)
inc=diff(parent,src);patch=diff(raw,src)
(out/'increment.patch').write_bytes(inc);(out/'candidate.patch').write_bytes(patch)
sha=lambda b:hashlib.sha256(b).hexdigest()
write_json(out/'proposal.json',{**meta,'target':'grouped-greedy-prompt-head','hypothesis':read(r/'proposal.json')['mechanism'],'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(patch),'child_sha256':sha(inc)})
