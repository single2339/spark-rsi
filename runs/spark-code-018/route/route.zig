pub var trace_layer: usize = 0;
fn gateTraffic(s: cuda.Stream, ex: weights.Experts, pick: u64, r: usize, slots: usize) !void {
    if (ex.count != 385 or slots != 7 or r > 512) return error.TraceShape;
    try s.synchronize();
    var ids: [512*7]i32=undefined;
    const d=s.d;
    try d.check(d.api.cuMemcpyDtoH_v2(&ids,pick,r*slots*4),"actual gate routing");
    var counts: [385]usize = @splat(0);
    for (ids[0..r*slots]) |id| {
        if (id<0 or id>=385) return error.TraceShape;
        counts[@intCast(id)]+=1;
    }
    var widths: [2][385]u32=undefined;
    try d.check(d.api.cuMemcpyDtoH_v2(&widths[0],ex.gate_k2,385*4),"gate k2");
    try d.check(d.api.cuMemcpyDtoH_v2(&widths[1],ex.up_k2,385*4),"up k2");
    var traffic: [3]u64=@splat(0);
    var active: [3]usize=@splat(0);
    var shared: [3]u64=@splat(0);
    var short:usize=0;
    var paired:usize=0;
    for (counts,0..) |n,e| {
        if (n==0) continue;
        const w:u64=@as(u64,ex.dims)*ex.width*(widths[0][e]+widths[1][e])/16;
        for ([_]usize{1,16,32},0..) |tile,j| {
            const blocks=if (tile==1) @as(usize,1) else (n+tile-1)/tile;
            active[j]+=blocks;
            traffic[j]+=w*blocks;
            if (e==384) shared[j]+=w*blocks;
        }
        paired+=n/32+@intFromBool(n%32>16);
        short+=@intFromBool(n%32>0 and n%32<=16);
    }
    const maxu=@min(r*slots,385);
    std.debug.print("{{\"gate_traffic_layer\":{d},\"rows\":{d},\"bytes\":[{d},{d},{d}],\"shared_bytes\":[{d},{d},{d}],\"live_tiles\":[{d},{d},{d}],\"sparse_tiles\":{d},\"dense_tiles\":{d},\"grid16\":{d},\"grid32\":{d}}}\n", .{trace_layer,r,traffic[0],traffic[1],traffic[2],shared[0],shared[1],shared[2],active[0],active[1],active[2],short,paired,4*listLen(r*slots,maxu,64),listLen(r*slots,maxu,32)});
}
