pub var trace_layer: usize = 0;
var probes: ?[3]cuda.Function = null;

fn replayGate(k: *const Kernels, s: cuda.Stream, original: cuda.Function, args: *cuda.Args, sc: *const Scratch, r: usize, d: usize, i: usize, n: usize, cfg: [4]usize, ex: weights.Experts) !void {
    if (k.codebook != 2 or d != 5120 or i != 1152 or sc.slots != 7 or cfg[1] != 4 or cfg[2] != 4 or ex.count != 385) return error.UnsupportedReplay;
    if (probes == null) {
        const module = try cuda.Module.load(s.d, @embedFile("read.cubin"));
        probes = .{ try module.function("sharedList"), try module.function("routed16"), try module.function("routed32") };
    }
    const p = r * sc.slots;
    const count = 2 * p * i;
    const shared_n = (r + mma_rows_gu - 1) / mma_rows_gu;
    const routed_n = listLen(p, @min(p, ex.count), rows_rows_d);
    var shared_work = try cuda.DeviceBuffer.alloc(s.d, shared_n * 8);
    defer shared_work.free();
    const alloc = std.heap.page_allocator;
    const ref = try alloc.alloc(u32, count);
    defer alloc.free(ref);
    const tmp = try alloc.alloc(u32, count);
    defer alloc.free(tmp);
    var filter: cuda.Args = .{};
    for ([_]u64{ sc.work_gu, shared_work.ptr, sc.ids, sc.count }) |v| filter.add(v);
    i32a(&filter, n);
    i32a(&filter, shared_n);
    var shared: cuda.Args = .{};
    var routed: cuda.Args = .{};
    for ([_]*cuda.Args{ &shared, &routed }, [_]usize{ shared_n, routed_n }, [_]u64{ shared_work.ptr, sc.work_d }) |arm, items, work| {
        for ([_]u64{ sc.xg, sc.xu, ex.gate_ptr, ex.up_ptr, ex.gate_k2, ex.up_k2, sc.ids, sc.count, sc.members, sc.z }) |v| arm.add(v);
        for ([_]usize{d,i,p,cfg[2],cfg[1],memberStride(r),sc.slots,items}) |v| i32a(arm,v);
        arm.add(work);
    }
    var a = try cuda.Event.init(s.d, true);
    defer a.deinit();
    var b = try cuda.Event.init(s.d, true);
    defer b.deinit();
    const order = if (trace_layer % 2 == 0) [_]u32{0,16,32,32,16,0} else [_]u32{0,32,16,16,32,0};
    for (order, 0..) |bm, rep| {
        try s.d.check(s.d.api.cuMemsetD32Async(sc.z, 0x7fc00001, count, s.handle), "poison projection output");
        try a.record(s);
        if (bm == 0) {
            try launch(original, s, .{1,i/mma_cols,n*2}, 256, args);
        } else {
            try s.d.check(s.d.api.cuMemsetD32Async(shared_work.ptr, 0x7fffffff, 2*shared_n, s.handle), "initialize shared work");
            try launch(probes.?[0], s, .{(n+255)/256,1,1}, 256, &filter);
            try launch(original, s, .{1,i/mma_cols,shared_n*2}, 256, &shared);
            const sh: u32 = 2 * (bm*8 + 4*8*6)*16;
            try cuda.launch.launch(probes.?[if (bm==16) @as(usize,1) else 2], .{.grid=.{.x=32/bm,.y=@intCast(i/128),.z=@intCast(2*routed_n)}, .block=.{.x=128}, .shared=sh}, s, &routed);
        }
        try b.record(s);
        try s.synchronize();
        const target=if(rep==0) ref else tmp;
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(target.ptr,sc.z,count*4), "compare raw gate/up FP32");
        var different:usize=0;
        var nonfinite:usize=0;
        for(target,ref) |x,y| {
            different+=@intFromBool(x!=y);
            nonfinite+=@intFromBool(!std.math.isFinite(@as(f32,@bitCast(x))));
        }
        std.debug.print("{{\"routed_bm\":{d},\"layer\":{d},\"rows\":{d},\"rep\":{d},\"ms\":{d:.6},\"different\":{d},\"nonfinite\":{d},\"words\":{d}}}\n",.{bm,trace_layer,r,rep,try cuda.Event.elapsedMs(a,b),different,nonfinite,count});
    }
}
