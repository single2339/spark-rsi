pub var trace_layer: usize = 0;
var short_gate: ?[2]cuda.Function = null;
fn replayGate(k: *const Kernels, s: cuda.Stream, original: cuda.Function, args: *cuda.Args, sc: *const Scratch, r: usize, d: usize, i: usize, n: usize, cfg: [4]usize) !void {
    if (k.codebook != 2 or d != 5120 or i != 1152 or sc.slots != 7 or cfg[1] != 4 or cfg[2] != 4) return error.UnsupportedReplay;
    if (short_gate == null) {
        const module = try cuda.Module.load(s.d, @embedFile("read.cubin"));
        short_gate = .{ try module.function("gate16"), try module.function("gate32") };
    }
    const count = 2 * r * sc.slots * i;
    const alloc = std.heap.page_allocator;
    const ref = try alloc.alloc(u32, count);
    defer alloc.free(ref);
    const tmp = try alloc.alloc(u32, count);
    defer alloc.free(tmp);
    var a = try cuda.Event.init(s.d, true);
    defer a.deinit();
    var b = try cuda.Event.init(s.d, true);
    defer b.deinit();
    const order = if (trace_layer%2==0) [_]u32{0,16,32,32,16,0} else [_]u32{0,32,16,16,32,0};
    for (order,0..) |size,rep| {
        try s.d.check(s.d.api.cuMemsetD32Async(sc.z, 0x7fc00001, count, s.handle), "poison gate output");
        try a.record(s);
        if (size == 0) {
            try launch(original,s,.{1,i/mma_cols,n*2},256,args);
        } else {
            const shared: u32 = 3 * (size*72*2 + 4*8*64*4);
            try cuda.launch.launch(short_gate.?[@intFromBool(size==32)],.{
                .grid=.{.x=64/size,.y=@intCast(i/128),.z=@intCast(n*2)},.block=.{.x=128},.shared=shared},s,args);
        }
        try b.record(s);
        try s.synchronize();
        const target=if(rep==0) ref else tmp;
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(target.ptr,sc.z,count*4),"compare gate projections");
        var different:usize=0;
        var nonfinite:usize=0;
        for(target,ref) |x,y| {
            different+=@intFromBool(x!=y);
            nonfinite+=@intFromBool(!std.math.isFinite(@as(f32,@bitCast(x))));
        }
        std.debug.print("{{\"gate_short_rows\":{d},\"layer\":{d},\"rows\":{d},\"rep\":{d},\"ms\":{d:.6},\"different\":{d},\"nonfinite\":{d},\"words\":{d}}}\n",.{size,trace_layer,r,rep,try cuda.Event.elapsedMs(a,b),different,nonfinite,count});
    }
}
