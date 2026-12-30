import difflib,hashlib,json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
base=Path('runs/spark-code-038/parent-source')
published=Path('domains/spark/patches/grouped-greedy-prompt-head')
meta=json.loads((published/'proposal.json').read_text())
f='zig/src/families/dsv41/'
l,m,rd=[f+n+'.zig' for n in ('lanes','model','round')]
cu='zig/kernels/cuda/experts_prefill.cu'
files=sorted(set(meta['source_files'])|{cu,rd})
raw={k:(up/k).read_text() for k in files}
parent={k:((base/k).read_text() if k in meta['source_files'] else raw[k]) for k in files}
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[k].splitlines(True),b[k].splitlines(True),fromfile='a/'+k,tofile='b/'+k)) for k in files).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha(diff(raw,parent))==meta['patch_sha256']
for mode in ('service','shadow'):
    src=parent.copy()
    def sub(k,a,b):
        assert src[k].count(a)==1,(k,a)
        src[k]=src[k].replace(a,b)
    src[cu]+='\n'+(r/'shard.cu').read_text()
    sub(rd,'    xc: u64,','    compact_fn: ?cuda.Function,\n    compact_rank: i32,\n    xc: u64,')
    sub(rd,'        rd.r = 0;', '        rd.r = 0;\n        rd.compact_fn = null;\n        rd.compact_rank = 0;')
    sub(m,'    amax_host:','    compact_module: ?cuda.Module,\n    compact_fn: ?cuda.Function,\n    amax_host:')
    anchor='        m.rd = try round.Round.init(&m.eng, &m.arena, a, o.pool);'
    sub(m,anchor,anchor+'''
        m.compact_module = null;
        m.compact_fn = null;
        if (m.world == 2 and !o.graphs and m.w.head.n == 64640 and (d.capability(0) catch 0) == 121) {
            m.compact_module = try cuda.Module.load(d, cuda.kernels.experts_prefill);
            errdefer m.compact_module.?.unload();
            m.compact_fn = try m.compact_module.?.function("tf_compact_vocab");
            m.rd.compact_rank = @intCast(m.rank);
        }
        errdefer if (m.compact_module) |*module| module.unload();''')
    sub(m,'        if (m.img_buf) |*b| b.free();\n        m.spans.deinit','        if (m.compact_module) |*module| module.unload();\n        if (m.img_buf) |*b| b.free();\n        m.spans.deinit')
    sub(l,'fill_group_head = 11 };','fill_group_head = 11, verify_compact = 12 };')
    sub(l,'            11 => .fill_group_head,','            11 => .fill_group_head,\n            12 => .verify_compact,')
    sub(l,'            .verify => {','''            .verify, .verify_compact => {
                if (kind == .verify_compact) m.rd.compact_fn = m.compact_fn orelse return error.MissingCompactKernel;
                defer m.rd.compact_fn = null;''')
    start=src[l].index('        var greedy = true;'); end=src[l].index('        const tokens:',start)
    greedy=src[l][start:end];src[l]=src[l][:start]+src[l][end:]
    sub(l,'        if (try self.begin(.verify)) {',greedy+'''        const compact = greedy and m.compact_fn != null and !logits_sha and !m.prof;
        if (compact) m.rd.compact_fn = m.compact_fn;
        defer m.rd.compact_fn = null;
        if (try self.begin(if (compact) .verify_compact else .verify)) {''')
    sub(l,'if (greedy) try m.roundArgmax(rows.ids.len)', 'if (compact) try m.compactArgmax(rows.ids.len) else if (greedy) try m.roundArgmax(rows.ids.len)')
    sub(m,'    pub fn roundArgmax(','''    pub fn compactArgmax(m: *Model, rows: usize) ![]const u32 {
        const Pair = extern struct { key: u32, id: i32 };
        var pairs: [2 * round.max_rows]Pair = undefined;
        try m.stream.synchronize();
        try m.ctx.d.check(m.ctx.d.api.cuMemcpyDtoH_v2(&pairs, m.rd.compact_pairs, rows * 2 * @sizeOf(Pair)), "compact shard winners");
        for (0..rows) |i| {
            const a = pairs[i];
            const b = pairs[rows+i];
            m.amax_host[i] = if (a.id == -2) 0 else if (b.id >= 0 and (a.id < 0 or b.key > a.key)) @intCast(b.id) else @intCast(a.id);
        }
SHADOW
        return m.amax_host[0..rows];
    }

    pub fn roundArgmax('''.replace('SHADOW','''        const expected = m.amax_host;
        const full = try m.roundArgmax(rows);
        if (!std.mem.eql(u32, full, expected[0..rows])) return error.CompactArgmaxMismatch;
        std.debug.print("{{\\"compact_checked_rows\\":{d}}}\\n", .{rows});''' if mode=='shadow' else ''))
    sub(rd,'    compact_rank: i32,','    compact_rank: i32,\n    compact_pairs: u64,')
    sub(rd,'        rd.compact_rank = 0;','        rd.compact_rank = 0;\n        rd.compact_pairs = try a.take(R * 2 * 8);')
    anchor='    const hh = if (e.two) |tw| tw.hw[0] + tw.hw[1] else hn;'
    sub(rd,anchor,'''    if (rd.compact_fn) |kernel| {
        var args: cuda.Args = .{};
        args.add(rd.hl);
        args.add(@as(i32, @intCast(hn)));
        args.add(rd.compact_rank);
        args.add(rd.logits);
        try cuda.launch.launch(kernel, .{ .grid = .{ .x = @intCast(R) }, .block = .{ .x = 256 } }, e.s, &args);
        try e.gatherF32(rd.logits, rd.compact_pairs, R * 2);
        const Notice = struct { var seen = false; };
        if (!Notice.seen) {
            std.debug.print("rsi compact target head\\n", .{});
            Notice.seen = true;
        }
SHADOW
    }
'''.replace('SHADOW', '        try rd.mark(e, .head);\n        return;' if mode=='service' else '')+anchor)
    out=r/mode;out.mkdir(exist_ok=True)
    patch=diff(raw,src);inc=diff(parent,src)
    (out/'candidate.patch').write_bytes(patch);(out/'increment.patch').write_bytes(inc)
    write_json(out/'proposal.json',{**meta,'target':'compact-target-argmax','hypothesis':'Exchange one exact winner per target verification row per rank and preserve full logits for sampled rows.','patch_sha256':sha(patch),'child_sha256':sha(inc),'parent_sha256':meta['patch_sha256'],'source_files':{k:sha(raw[k].encode()) for k in files if src[k]!=raw[k]}})
