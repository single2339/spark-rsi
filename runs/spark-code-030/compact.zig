fn compactGather(aio: *engram_aio.Aio, two: ?*engram_aio.Aio, t: engram_io.Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
    if (ids.len < 512 or ids.len > std.math.maxInt(u32)) return nativeGather(aio, two, t, ids, out_w, out_s);
    const a = aio.gpa;
    var by_id: std.AutoHashMapUnmanaged(i64, u32) = .empty;
    defer by_id.deinit(a);
    by_id.ensureTotalCapacity(a, @intCast(ids.len)) catch return nativeGather(aio, two, t, ids, out_w, out_s);
    const index = a.alloc(u32, ids.len) catch return nativeGather(aio, two, t, ids, out_w, out_s);
    defer a.free(index);
    const unique = a.alloc(i64, ids.len) catch return nativeGather(aio, two, t, ids, out_w, out_s);
    defer a.free(unique);
    var n: usize = 0;
    for (ids, 0..) |id, i| {
        const gop = by_id.getOrPutAssumeCapacity(id);
        if (!gop.found_existing) {
            unique[n] = id;
            gop.value_ptr.* = @intCast(n);
            n += 1;
        }
        index[i] = gop.value_ptr.*;
    }
    if (n == ids.len) return nativeGather(aio, two, t, ids, out_w, out_s);
    try nativeGather(aio, two, t, unique[0..n], out_w[0..n*t.row_w], out_s[0..n*t.row_s]);
    var i = ids.len;
    while (i > 0) {
        i -= 1;
        const j: usize = index[i];
        if (j == i) continue;
        @memcpy(out_w[i*t.row_w..][0..t.row_w], out_w[j*t.row_w..][0..t.row_w]);
        @memcpy(out_s[i*t.row_s..][0..t.row_s], out_s[j*t.row_s..][0..t.row_s]);
    }
}
