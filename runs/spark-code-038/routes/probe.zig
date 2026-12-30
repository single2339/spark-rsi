pub fn cohortRoutes(s: cuda.Stream, ex: weights.Experts, groups: []const RoutedRows, li: usize) !void {
    if (groups.len != 4 or ex.count != 385) return error.BadCohortTrace;
    try s.synchronize();
    var mask: [385]u8 = @splat(0);
    var picks: [512*7]i32 = undefined;
    for (groups,0..) |group,j| {
        if (group.rows > 512) return error.BadCohortTrace;
        const rows = picks[0..group.rows*7];
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(rows.ptr,group.pick,rows.len*4),"cohort routes");
        for (rows) |id| {
            if (id<0 or id>=385) return error.BadCohortTrace;
            mask[@intCast(id)] |= @as(u8,1) << @intCast(j);
        }
    }
    var bits: [3][385]u32 = undefined;
    for ([_]u64{ex.gate_k2, ex.up_k2, ex.down_k2},0..) |ptr,j|
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(&bits[j],ptr,385*4),"cohort weight widths");
    var bytes: [16]u64 = @splat(0);
    for (mask,0..) |used,id| {
        if (used==0) continue;
        bytes[used] += @as(u64,ex.dims)*ex.width*(bits[0][id]+bits[1][id])/16
                      + @as(u64,ex.down_k)*ex.down_n*bits[2][id]/16;
    }
    std.debug.print("{{\"cohort_routes\":{d},\"rows\":[{d},{d},{d},{d}],\"mask_bytes\":[", .{li,groups[0].rows,groups[1].rows,groups[2].rows,groups[3].rows});
    for (bytes,0..) |v,i| std.debug.print("{s}{d}", .{if (i==0) "" else ",",v});
    std.debug.print("]}}\n", .{});
}
