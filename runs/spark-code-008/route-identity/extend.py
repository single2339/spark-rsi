from pathlib import Path
import difflib
r=Path(__file__).parent
f='zig/src/families/dsv41/draft.zig'
s=(Path('runs/spark-code-001/upstream')/f).read_text()
sig='    pub fn pass(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, probe: ?Probe) !void {'
assert s.count(sig)==1
body=r'''
        try dr.passAnchored(e,ch,pool,tokens,q0,q0,slots,steps,probe);
        if (probe != null or tokens.len == 0) return;
        const first = dr.drafts;
        const confidences = dr.confs;
        defer {
            dr.drafts = first;
            dr.confs = confidences;
            dr.steps = steps;
            dr.streams = tokens.len;
        }
        var next_id: [max_streams]i64 = undefined;
        var pos: [max_streams]i64 = undefined;
        for (0..tokens.len) |i| {
            next_id[i] = first[i][steps-1];
            pos[i] = q0[i] + @as(i64,@intCast(steps));
        }
        const n = tokens.len;
        var a=try cuda.Event.init(e.d,true);
        defer a.deinit();
        var b=try cuda.Event.init(e.d,true);
        defer b.deinit();
        try a.record(e.s);
        try dr.passAnchored(e,ch,pool,next_id[0..n],pos[0..n],q0,slots,dr.n,null);
        try b.record(e.s);
        try e.s.synchronize();
        const ms=try cuda.Event.elapsedMs(a,b);
        for (0..n) |i| {
            var aa:[max_block*12]u8=undefined;
            var bb:[max_block*12]u8=undefined;
            const enc = std.base64.standard.Encoder;
            std.debug.print("{{\"draft_anchor\":{d},\"slot\":{d},\"id\":{d},\"first\":\"{s}\",\"second\":\"{s}\",\"pass_ms\":{d:.4}}}\n",
                .{q0[i],slots[i],tokens[i],enc.encode(&aa,std.mem.sliceAsBytes(first[i][0..steps])),enc.encode(&bb,std.mem.sliceAsBytes(dr.drafts[i][0..dr.n])),ms});
        }
    }
'''
s2=s.replace(sig,sig+body+'\n'+sig.replace('pub fn pass(', 'fn passAnchored(').replace('q0: []const i64,','q0: []const i64, context_end: []const i64,'))
s2=s2.replace('hv[2 * max_rows + r] = q0[i] - 1;', 'hv[2 * max_rows + r] = context_end[i] - 1;')
path=r/'trace.patch'
orig=path.read_bytes()
assert ('b/'+f).encode() not in orig
path.write_bytes(orig+''.join(difflib.unified_diff(s.splitlines(True),s2.splitlines(True),fromfile='a/'+f,tofile='b/'+f)).encode())
