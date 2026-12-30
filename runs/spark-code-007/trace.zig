pub const GroupPhase = enum { begin, setup, replay, engram, mix_attn, attention, gather_a, mix_ffn, route, pack, prepare, gate_up, activate, down, combine, scatter, small_expert, gather_m, head };
pub const GroupTrace = struct {
    const Entry = struct { event: cuda.Event, layer: usize = 0, phase: GroupPhase = .begin };
    gpa: std.mem.Allocator,
    entries: []Entry,
    used: usize = 0,
    layer: usize = 0,
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, slots: usize) !GroupTrace {
        const entries = try gpa.alloc(Entry, slots);
        var made: usize = 0;
        errdefer {
            for (entries[0..made]) |*v| v.event.deinit();
            gpa.free(entries);
        }
        for (entries) |*v| {
            v.* = .{ .event = try cuda.Event.init(d, true) };
            made += 1;
        }
        return .{ .gpa = gpa, .entries = entries };
    }
    pub fn deinit(t: *GroupTrace) void {
        for (t.entries) |*v| v.event.deinit();
        t.gpa.free(t.entries);
    }
    pub fn finish(t: *GroupTrace, requests: usize, total: usize, layers: usize) !void {
        if (layers != 40 or t.used < 2) return error.BadTrace;
        const nf = @typeInfo(GroupPhase).@"enum".field_names.len;
        var sums: [42][nf]f64 = @splat(@splat(0));
        try t.entries[t.used - 1].event.synchronize();
        for (t.entries[1..t.used], 0..) |v,i| sums[v.layer][@intFromEnum(v.phase)] += try cuda.Event.elapsedMs(t.entries[i].event,v.event);
        for (sums,0..) |row,li| {
            std.debug.print("{{\"group_layer\":{d},\"requests\":{d},\"input_rows\":{d},\"ms\":{{", .{li,requests,total});
            inline for (@typeInfo(GroupPhase).@"enum".field_names,0..) |f,j| {
                if (j != 0) std.debug.print(",", .{});
                std.debug.print("\"{s}\":{d:.4}", .{f,row[j]});
            }
            std.debug.print("}}}}\n", .{});
        }
    }
};
pub var group_trace: ?*GroupTrace = null;
pub fn groupMark(s: cuda.Stream, phase: GroupPhase) !void {
    const t = group_trace orelse return;
    if (t.used == t.entries.len) return error.TraceOverflow;
    const v = &t.entries[t.used];
    v.layer = t.layer;
    v.phase = phase;
    try v.event.record(s);
    t.used += 1;
}

