const ReadSegment = extern struct { ptr: u64, words: u64 };
const ReadProbe = struct { kernel: cuda.Function, segments: cuda.DeviceBuffer, hashes: cuda.DeviceBuffer };
var read_probe: ?ReadProbe = null;
fn readWeights(e: *const Engine, li: usize, picks: u64, rows: usize, slots: usize, expert_ms: f32) !void {
    const ex = e.w.layers[li].experts;
    if (li >= 40 or ex.count != 385 or rows > max_rows or slots != 7) return error.ReadShape;
    const tiles = 32;
    const warps = 8;
    if (read_probe == null) {
        const module = try cuda.Module.load(e.d, @embedFile("read.cubin"));
        read_probe = .{ .kernel = try module.function("read_weights"),
            .segments = try cuda.DeviceBuffer.alloc(e.d, 3 * 385 * @sizeOf(ReadSegment)),
            .hashes = try cuda.DeviceBuffer.alloc(e.d, 3 * 385 * tiles * warps * 4) };
    }
    const probe = read_probe.?;
    var ids: [max_rows * 7]i32 = undefined;
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(&ids, picks, rows * slots * 4), "read picks");
    var used: [385]bool = @splat(false);
    for (ids[0..rows * slots]) |id| {
        if (id < 0 or id >= 385) return error.BadExpert;
        used[@intCast(id)] = true;
    }
    var items: [3 * 385]ReadSegment = undefined;
    var size: u64 = 0;
    var n: usize = 0;
    for ([_]u64{ ex.gate_ptr, ex.up_ptr, ex.down_ptr }, [_]u64{ ex.gate_k2, ex.up_k2, ex.down_k2 }, 0..) |table, width_table, j| {
        var ptrs: [385]u64 = undefined;
        var widths: [385]u32 = undefined;
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(&ptrs, table, 385 * 8), "read pointers");
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(&widths, width_table, 385 * 4), "read widths");
        for (used, 0..) |needed, id| {
            if (!needed) continue;
            const dims: u64 = if (j == 2) @as(u64, ex.down_k) * ex.down_n else @as(u64, ex.dims) * ex.width;
            const bytes = dims * widths[id] / 16;
            if (widths[id] < 2 or widths[id] > 16 or ptrs[id] == 0 or (ptrs[id] | bytes) % 16 != 0) return error.InvalidWeight;
            items[n] = .{ .ptr = ptrs[id], .words = bytes / 16 };
            n += 1;
            size += bytes;
        }
    }
    try e.d.check(e.d.api.cuMemcpyHtoD_v2(probe.segments.ptr, &items, n * @sizeOf(ReadSegment)), "upload segments");
    var args = cuda.Args{};
    args.add(probe.segments.ptr);
    args.add(probe.hashes.ptr);
    var clocks: [3]cuda.Event = undefined;
    for (&clocks) |*ev| ev.* = try cuda.Event.init(e.d, true);
    defer for (&clocks) |*ev| ev.deinit();
    try clocks[0].record(e.s);
    for (1..3) |pass| {
        try cuda.launch.launch(probe.kernel, .{ .grid = .{ .x = tiles, .y = @intCast(n) }, .block = .{ .x = warps * 32 } }, e.s, &args);
        try clocks[pass].record(e.s);
    }
    try e.s.synchronize();
    var partial: [256]u32 = undefined;
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(&partial, probe.hashes.ptr, @sizeOf(@TypeOf(partial))), "sample read digest");
    var check: u32 = 0;
    for (partial) |v| check ^= v;
    std.debug.print("{{\"read_layer\":{d},\"rows\":{d},\"segments\":{d},\"bytes\":{d},\"expert_ms\":{d:.5},\"read1_ms\":{d:.5},\"read2_ms\":{d:.5},\"digest\":{d}}}\n", .{li, rows, n, size, expert_ms, try cuda.Event.elapsedMs(clocks[0], clocks[1]), try cuda.Event.elapsedMs(clocks[1], clocks[2]), check});
}
