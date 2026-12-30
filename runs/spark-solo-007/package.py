from source import *
from trace_prepare import record_windows
from spark_rsi.evolve import write_json
r=Path(__file__).parent
D='zig/src/families/dsv41/draft.zig'
L='zig/src/families/dsv41/lanes.zig'
E='zig/src/families/dsv41/exl3_experts.zig'
C='zig/kernels/cuda/experts_prefill.cu'
options={
'HINT2':'Add 2 to the first draft logit of the previous target off-path forecast only when the new verified seed and position match. The normal Markov argmax and the exact verifier remain in control.',
'HINT4MISS':'Use the same soft target hint only after an immediate first-position mismatch, with logit bonus 4. Excludes windows where some drafts were accepted before the mismatch.',
'TAP':'Give the first draft query one extra copy of the most recent absorbed target KV in each draft attention stage. Keep all original history and all three block keys.',
'TAPALL':'Give all three draft queries one extra copy of the last target KV. Tests whether improving later draft states helps the first prediction through bidirectional attention.'}
def make(arm,why):
    orig,src=sources();parent=src.copy()
    record_windows(src)
    for a,b in [('if (n == 1) {\n                std.debug.print("{{\\"draft','if (self.prof != null and n == 1) {\n                std.debug.print("{{\\"draft'),('if (windows.len == 1 and greedy) {\n            const w=','if (self.prof != null and windows.len == 1 and greedy) {\n            const w=')]:replace(src,L,a,b)
    notice='const Notice = struct { var printed = std.atomic.Value(bool).init(false); };\n            if (!Notice.printed.load(.monotonic) and !Notice.printed.swap(true,.monotonic)) std.debug.print("rsi solo '+arm+'\\n", .{});'
    if arm.startswith('HINT'):
        replace(src,L,'    nheld: usize = 0,','''    nheld: usize = 0,
    hint_pos: ?u64 = null,
    hint_seed: u32 = 0,
    hint_id: u32 = 0,''')
        key='            @memcpy(o.drafts[0..w.held], l.held[0..w.held]);'
        cond=' and j == 0' if arm=='HINT4MISS' else ''
        replace(src,L,key,'''            l.hint_pos = null;
            if (greedy and windows.len == 1 and w.held > 0 and w.tokens.len == 0) {
                for (l.held[0..w.held],0..) |guess,j| {
                    const verified = tokens[row0+j];
                    if (guess != verified) {
                        if (j+1 < w.rows()'''+cond+''') {
                            l.hint_pos = w.stream.cache_len + j + 1;
                            l.hint_seed = verified;
                            l.hint_id = tokens[row0+j+1];
                        }
                        break;
                    }
                }
            }
'''+key)
        replace(src,D,'    noise: i64,','    noise: i64,\n    target_hint: u32 = std.math.maxInt(u32),')
        replace(src,D,'        dr.noise = c.dspark_noise;', '        dr.noise = c.dspark_noise;\n        dr.target_hint = std.math.maxInt(u32);')
        key='        if (try self.begin(.pass)) {'
        replace(src,L,key,'''        const lane=asked[0];
        const hint: u32 = if (n == 1 and steps <= 3 and lane.hint_pos != null and lane.hint_pos.? == q0[0] and lane.hint_seed == tokens[0]) lane.hint_id else std.math.maxInt(u32);
        m.dr.?.target_hint = hint;
'''+key)
        key='                try self.wire.int(gpa, i64, slots[i]);\n            }'
        replace(src,L,key,key+'\n            if (hint != std.math.maxInt(u32)) try self.wire.int(gpa,u32,hint);')
        key='                m.pass(tokens[0..n], q0[0..n], slots[0..n], steps) catch |err| refused(err);'
        replace(src,L,key,'                m.dr.?.target_hint = if (r.at < r.b.len) try r.int(u32) else std.math.maxInt(u32);\n'+key)
        gain=2 if arm=='HINT2' else 4
        src[C]+='\nextern "C" __global__ void tf_draft_hint(float* value) { *value += '+str(gain)+'.0f; }\n'
        replace(src,E,'    solo_gate: cuda.Function = undefined,','    solo_gate: cuda.Function = undefined,\n    draft_hint: cuda.Function = undefined,')
        replace(src,E,'            k.solo_module = module;','            k.draft_hint = module.function("tf_draft_hint") catch { module.unload(); return k; };\n            k.solo_module = module;')
        key='        try dr.mk.steps(t, dr.local, dr.out, ts, N, n, steps, dr.msc, .{ .ctx = &g, .run = MarkovGather.run });'
        replace(src,D,key,'''        if (N == 1 and n == 3 and dr.graphs == null and e.world == 2 and e.two == null and e.ex.solo_module != null and dr.target_hint / dr.mk.n_cols == dr.mk.seg0) {
            '''+notice+'''
            var args: cuda.Args = .{};
            args.add(dr.local + 4 * (@as(usize,dr.target_hint) % dr.mk.n_cols));
            try cuda.launch.launch(e.ex.draft_hint,.{ .grid=.{.x=1}, .block=.{.x=1} },e.s,&args);
        }
'''+key)
    else:
        replace(src,D,'    noise: i64,','    noise: i64,\n    recent_row: ?usize = null,')
        replace(src,D,'        dr.noise = c.dspark_noise;', '        dr.noise = c.dspark_noise;\n        dr.recent_row = null;')
        k='        const bw: usize = if (R > tri.decode_rows) pick_pad else n;'
        replace(src,D,k,'''        dr.recent_row = if (N == 1 and n == 3 and e.world == 2 and e.two == null and dr.graphs == null and q0[0] > 0 and slots[0] >= 0 and slots[0] < pool.slots)
            @as(usize,@intCast(slots[0]))*pool.ring + @as(usize,@intCast(q0[0]-1))%pool.ring else null;
        const bw: usize = if (R > tri.decode_rows) pick_pad else n + @intFromBool(dr.recent_row != null);''')
        k='                for (0..n) |k| hb[r * bw + k] = @intCast(i * n + k);'
        replace(src,D,k,k+'\n                if (dr.recent_row != null'+(' and j == 0' if arm=='TAP' else '')+') hb[r*bw+n] = @intCast(R);')
        k='        // each row sees its stream\'s 128 newest absorbed positions (to q0 - 1) and every block row of its stream'
        replace(src,D,k,'''        if (dr.recent_row) |ring_index| {
            '''+notice+'''
            try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dr.kvb + R*hd*2, pool.rings[j] + ring_index*hd*2, hd*2, e.s.handle),"copy recent draft KV");
        }
'''+k)
        replace(src,D,'            .n_idx = dr.n,','            .n_idx = dr.n + @intFromBool(dr.recent_row != null),')
    d=r/arm;d.mkdir();inc=patch(parent,src);full=patch(orig,src)
    (d/'increment.patch').write_bytes(inc);(d/'candidate.patch').write_bytes(full)
    write_json(d/'proposal.json',{**meta,'target':arm,'hypothesis':why,'source_files':{k:sha(v.encode()) for k,v in orig.items()},'parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
    return d

def make_cached(parent_arm,why):
    orig,parent=sources()
    prior=r/parent_arm
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name,value in parent.items():
            f=root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(value)
        subprocess.run(['git','apply','-'],input=(prior/'increment.patch').read_bytes(),cwd=root,check=True)
        src={n:(root/n).read_text() for n in parent}
    assert patch(orig,src)==(prior/'candidate.patch').read_bytes()
    replace(src,D,'    noise: i64,','    noise: i64,\n    cached_pick_width: usize,')
    replace(src,D,'        dr.noise = c.dspark_noise;','        dr.noise = c.dspark_noise;\n        dr.cached_pick_width = 0;')
    key='        try prompt.upload(e, dr.bidx, &hb, R * bw * 8);'
    replace(src,D,key,'''        const solo = N == 1 and n == 3 and dr.graphs == null and probe == null and e.world == 2 and e.two == null;
        if (!solo or dr.cached_pick_width != bw) {
            dr.cached_pick_width = 0;
            try prompt.upload(e, dr.bidx, &hb, R * bw * 8);
            if (solo) dr.cached_pick_width = bw;
        }
        const original_out = dr.out;
        defer dr.out = original_out;
        if (solo) {
            // Row zero holds the seed. Its IDs are dead after the block embedding and before Markov selection.
            dr.out = dr.rows;
            const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic)) std.debug.print("rsi solo CACHED\\n", .{});
        }''')
    replace(src,D,'        try prompt.upload(e, dr.out, &ho, N * ts * 8);','        if (!solo) try prompt.upload(e, dr.out, &ho, N * ts * 8);')
    d=r/'CACHED';d.mkdir();inc=patch(parent,src);full=patch(orig,src)
    (d/'increment.patch').write_bytes(inc);(d/'candidate.patch').write_bytes(full)
    write_json(d/'proposal.json',{**meta,'target':'CACHED','predictor':parent_arm,'hypothesis':why,'source_files':{k:sha(v.encode()) for k,v in orig.items()},'parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
    return d
