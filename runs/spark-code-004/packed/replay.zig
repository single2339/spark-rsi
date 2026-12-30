// Diagnostic only. Keep real rows on their original rank and never feed replay outputs to the service.
const replay_capacity = 512;
const row_gap = 8;
const Replay = struct {
    x: cuda.DeviceBuffer,
    pick: cuda.DeviceBuffer,
    wts: cuda.DeviceBuffer,
    gold: cuda.DeviceBuffer,
    rows: [4]usize = undefined,
    requests: usize = 0,
    n: usize = 0,

    fn init(e: *const Engine) !Replay {
        const d = e.c.hidden;
        const s = e.slots();
        var x = try cuda.DeviceBuffer.alloc(e.d, replay_capacity * d * 2);
        errdefer x.free();
        var pick = try cuda.DeviceBuffer.alloc(e.d, replay_capacity * s * 4);
        errdefer pick.free();
        var wts = try cuda.DeviceBuffer.alloc(e.d, replay_capacity * s * 4);
        errdefer wts.free();
        return .{ .x = x, .pick = pick, .wts = wts, .gold = try cuda.DeviceBuffer.alloc(e.d, replay_capacity * d * 4) };
    }

    fn release(r: *Replay) void {
        r.x.free();
        r.pick.free();
        r.wts.free();
        r.gold.free();
    }

    fn evaluate(r: *Replay, e: *const Engine, ch: *const Chunk, ex: weights.Experts, out: u64, start: usize, n: usize) !void {
        const d = e.c.hidden;
        const s = e.slots();
        const x = r.x.ptr + start * d * 2;
        const pick = r.pick.ptr + start * s * 4;
        const wts = r.wts.ptr + start * s * 4;
        const dst = out + start * d * 4;
        if (n < exl3_experts.exact_rows)
            try exl3_experts.decode(e.ex, e.s, ex, ch.xsd, x, d, pick, wts, dst, n, e.c.swiglu_limit)
        else
            try exl3_experts.prompt(e.ex, e.s, ex, ch.xs, x, d, pick, wts, dst, n, e.c.swiglu_limit);
    }

    fn measure(r: *Replay, e: *const Engine, ch: *const Chunk, li: usize) !void {
        const a = std.heap.page_allocator;
        const words = r.n * e.c.hidden;
        var out = try cuda.DeviceBuffer.alloc(e.d, (r.n + 3 * row_gap) * e.c.hidden * 4);
        defer out.free();
        var workspace = try Replay.init(e);
        defer workspace.release();
        const ws = exl3_experts.RoutedRows{ .x = workspace.x.ptr, .pick = workspace.pick.ptr, .wts = workspace.wts.ptr, .out = workspace.gold.ptr, .rows = replay_capacity };
        var groups: [4]exl3_experts.RoutedRows = undefined;
        var offset: usize = 0;
        for (r.rows, &groups) |n, *g| {
            g.* = .{ .x = r.x.ptr + offset * e.c.hidden * 2, .pick = r.pick.ptr + offset * e.slots() * 4, .wts = r.wts.ptr + offset * e.slots() * 4, .out = out.ptr + offset * e.c.hidden * 4, .rows = n };
            offset += n + row_gap;
        }
        const gold = try a.alloc(u32, words);
        defer a.free(gold);
        const got = try a.alloc(u32, words);
        defer a.free(got);
        try e.s.synchronize();
        try r.gold.download(0, std.mem.sliceAsBytes(gold));
        var start_event = try cuda.Event.init(e.d, true);
        defer start_event.deinit();
        var stop_event = try cuda.Event.init(e.d, true);
        defer stop_event.deinit();
        const ex = e.w.layers[li].experts;
        // One warmup for each arm. Then six pairs, alternating AB and BA.
        for (0..7) |rep| {
            for (0..2) |arm| {
                const joined = (arm + rep) % 2 == 1;
                try e.d.check(e.d.api.cuMemsetD8Async(out.ptr, 0xff, out.len, e.s.handle), "replay clear");
                try start_event.record(e.s);
                if (joined) {
                    try exl3_experts.promptBatch(e.ex, e.s, ex, ch.xs, ws, &groups, e.c.swiglu_limit);
                } else {
                    var off: usize = 0;
                    for (r.rows) |n| {
                        try r.evaluate(e, ch, ex, out.ptr, off, n);
                        off += n + row_gap;
                    }
                }
                try stop_event.record(e.s);
                try stop_event.synchronize();
                const ms = try cuda.Event.elapsedMs(start_event, stop_event);
                if (rep == 0) continue;
                var position: usize = 0;
                for (r.rows, 0..) |n, idx| {
                    const d = e.c.hidden;
                    try out.download((position + idx * row_gap) * d * 4, std.mem.sliceAsBytes(got[position * d ..][0 .. n * d]));
                    position += n;
                }
                var diff: usize = 0;
                var max_abs: f32 = 0;
                var nonfinite: usize = 0;
                for (got, gold) |v, t| {
                    if (v != t) diff += 1;
                    const actual: f32 = @bitCast(v);
                    const wanted: f32 = @bitCast(t);
                    if (!std.math.isFinite(actual) or !std.math.isFinite(wanted)) {
                        nonfinite += 1;
                    } else max_abs = @max(max_abs, @abs(actual - wanted));
                }
                std.debug.print("{{\"expert_replay\":true,\"layer\":{d},\"pair\":{d},\"joined\":{},\"rows\":{d},\"ms\":{d:.5},\"words\":{d},\"different\":{d},\"nonfinite\":{d},\"max_abs\":{d:.9}}}\n", .{li, rep, joined, r.n, ms, words, diff, nonfinite, max_abs});
            }
        }
    }
};
var replays: [40]?Replay = @splat(null);

fn captureReplay(e: *const Engine, ch: *const Chunk, li: usize) !void {
    if (li >= replays.len or e.two != null) return error.ReplayShape;
    if (replays[li] == null) replays[li] = try Replay.init(e);
    const r = &replays[li].?;
    if (r.requests >= r.rows.len or r.n + ch.n + r.requests * row_gap > replay_capacity) return error.ReplayShape;
    const widths = [_]usize{e.c.hidden * 2, e.slots() * 4, e.slots() * 4, e.c.hidden * 4};
    for (widths, [_]u64{r.x.ptr, r.pick.ptr, r.wts.ptr, r.gold.ptr}, [_]u64{ch.x, ch.pick, ch.wts, ch.pm}, 0..) |w, dst, src, j| {
        const off = r.n + if (j == 3) @as(usize, 0) else r.requests * row_gap;
        try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst + off * w, src, ch.n * w, e.s.handle), "capture routed rows");
    }
    r.rows[r.requests] = ch.n;
    r.requests += 1;
    r.n += ch.n;
    if (r.requests == r.rows.len) {
        try r.measure(e, ch, li);
        r.release();
        replays[li] = null;
    }
}
