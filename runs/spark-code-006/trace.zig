var trace_slots: [max_rows]usize = undefined;
var trace_previous: [40][385]bool = @splat(@splat(false));

fn traceDecode(e: *const Engine, li: usize, picks: u64, rows: usize, slots: usize) !void {
    const ex = e.w.layers[li].experts;
    if (li >= 40 or ex.count != 385 or rows > max_rows or slots != 7) return error.TraceShape;
    var ids: [max_rows * 7]i32 = undefined;
    var widths: [3][385]u32 = undefined;
    try e.s.synchronize();
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(&ids, picks, rows * slots * 4), "trace picks");
    for ([_]u64{ex.gate_k2, ex.up_k2, ex.down_k2}, 0..) |src, j|
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(&widths[j], src, 385 * 4), "trace widths");
    var lanes: [385]u64 = @splat(0);
    for (ids[0..rows * slots], 0..) |id, j| {
        if (id < 0 or id >= 385 or trace_slots[j / slots] >= 64) return error.TraceShape;
        lanes[@intCast(id)] |= @as(u64, 1) << @intCast(trace_slots[j / slots]);
    }
    var gate: u64 = 0;
    var down: u64 = 0;
    var separate: u64 = 0;
    var adjacent: u64 = 0;
    for (lanes, 0..) |mask, id| {
        if (mask != 0) {
            const g = @as(u64, ex.dims) * ex.width * (widths[0][id] + widths[1][id]) / 16;
            const d = @as(u64, ex.down_k) * ex.down_n * widths[2][id] / 16;
            if (trace_previous[li][id]) adjacent += g + d;
            gate += g;
            down += d;
            separate += (g + d) * @popCount(mask);
        }
        trace_previous[li][id] = mask != 0;
    }
    std.debug.print("{{\"decode_route\":{d},\"rows\":{d},\"gate_up\":{d},\"down\":{d},\"separate\":{d},\"adjacent\":{d}}}\n", .{li, rows, gate, down, separate, adjacent});
}

