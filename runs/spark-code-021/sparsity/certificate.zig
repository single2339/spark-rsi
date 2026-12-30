fn observeExactZeros(s: cuda.Stream, ex: weights.Experts, sc: Scratch, pick: u64, r: usize) !void {
    if (ex.count != 385) return;
    const p = r * sc.slots;
    const alloc = std.heap.page_allocator;
    const ids = try alloc.alloc(i32, p);
    defer alloc.free(ids);
    const words = try alloc.alloc(u16, p * @max(ex.dims, ex.width));
    defer alloc.free(words);
    try s.synchronize();
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(ids.ptr, pick, p * 4), "observe expert IDs");
    var used: [385]bool = @splat(false);
    for (ids) |id| {
        if (id < 0 or id >= used.len) return error.InvalidExpertId;
        used[@intCast(id)] = true;
    }
    for ([_]u64{sc.xg,sc.xu,sc.xd}, [_]usize{ex.dims,ex.dims,ex.width},0..) |ptr,width,projection| {
        if (width % 16 != 0 or width > 5120) return error.InvalidExpertWidth;
        const tiles = width/16;
        const nonzero = try alloc.alloc(bool, used.len * tiles);
        defer alloc.free(nonzero);
        @memset(nonzero,false);
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(words.ptr, ptr, p * width * 2), "observe rotated FP16 inputs");
        var zero_rows: usize = 0;
        var zero_tiles: usize = 0;
        var invalid: usize = 0;
        for (ids,0..) |id,member| {
            var row_live = false;
            for (0..tiles) |tile| {
                var live = false;
                for (words[member*width+tile*16..][0..16]) |word| {
                    const mag = word & 0x7fff;
                    if (mag >= 0x7c00) invalid += 1;
                    live = live or mag != 0;
                }
                if (live) nonzero[@as(usize,@intCast(id))*tiles+tile]=true else zero_tiles+=1;
                row_live = row_live or live;
            }
            if (!row_live) zero_rows+=1;
        }
        var active_experts: usize = 0;
        var shared_zero_tiles: usize = 0;
        var zero_experts: usize = 0;
        for (used,0..) |active,id| {
            if (!active) continue;
            active_experts+=1;
            const absent=std.mem.count(bool,nonzero[id*tiles..][0..tiles],&.{false});
            shared_zero_tiles+=absent;
            if (absent==tiles) zero_experts+=1;
        }
        std.debug.print("{{\"zero_projection\":{d},\"members\":{d},\"width\":{d},\"experts\":{d},\"zero_rows\":{d},\"zero_tiles\":{d},\"expert_zero_tiles\":{d},\"zero_experts\":{d},\"nonfinite\":{d}}}\n", .{projection,p,width,active_experts,zero_rows,zero_tiles,shared_zero_tiles,zero_experts,invalid});
    }
}

