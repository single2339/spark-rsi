pub var trace_layer: usize = 0;
var short_gate: ?[4]cuda.Function = null;
fn replayGate(k: *const Kernels, s: cuda.Stream, original: cuda.Function, args: *cuda.Args, sc: *const Scratch, r: usize, d: usize, i: usize, n: usize, cfg: [4]usize, ex: weights.Experts) !void {
    if (k.codebook != 2 or d != 5120 or i != 1152 or sc.slots != 7 or cfg[1] != 4 or cfg[2] != 4) return error.UnsupportedReplay;
    if (short_gate == null) {
        const module = try cuda.Module.load(s.d, @embedFile("read.cubin"));
        short_gate = .{ try module.function("gate16"), try module.function("gateMixed"), try module.function("gateCapped"), try module.function("gateNarrow") };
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
    const p=r*sc.slots;
    const nc=listLen(p,@min(p,ex.count),32);
    var compact:cuda.Args=.{};
    for ([_]u64{sc.xg,sc.xu,ex.gate_ptr,ex.up_ptr,ex.gate_k2,ex.up_k2,sc.ids,sc.count,sc.members,sc.z}) |v| compact.add(v);
    for ([_]usize{d,i,p,cfg[2],cfg[1],memberStride(r),sc.slots,nc}) |v| i32a(&compact,v);
    compact.add(sc.work_d);
    const order = switch(trace_layer%5) {
        0 => [_]u32{0,16,1,2,3,4,4,3,2,1,16,0},
        1 => [_]u32{0,1,2,3,4,16,16,4,3,2,1,0},
        2 => [_]u32{0,2,3,4,16,1,1,16,4,3,2,0},
        3 => [_]u32{0,3,4,16,1,2,2,1,16,4,3,0},
        else => [_]u32{0,4,16,1,2,3,3,2,1,16,4,0},
    };
    for (order,0..) |size,rep| {
        try s.d.check(s.d.api.cuMemsetD32Async(sc.z, 0x7fc00001, count, s.handle), "poison gate output");
        try a.record(s);
        if (size == 0) {
            try launch(original,s,.{1,i/mma_cols,n*2},256,args);
        } else if (size == 16 or size == 4) {
            const tw:u32=if(size==4) 4*ex.k2_gu[1] else 64;
            try cuda.launch.launch(short_gate.?[0],.{.grid=.{.x=4,.y=@intCast(i/128),.z=@intCast(n*2)},.block=.{.x=128},.shared=3*(16*72*2+4*8*tw*4)},s,args);
        } else {
            const narrow = size==3;
            const cols:u32=if(narrow) 64 else 128;
            const stages:u32=if(narrow) 3 else 2;
            try cuda.launch.launch(short_gate.?[size],.{.grid=.{.x=1,.y=@intCast(i/cols),.z=@intCast(nc*2)},.block=.{.x=128},.shared=stages*(32*72*2+4*(cols/16)*64*4)},s,&compact);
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
        std.debug.print("{{\"gate_short_rows\":{d},\"layer\":{d},\"rows\":{d},\"rep\":{d},\"ms\":{d:.6},\"different\":{d},\"nonfinite\":{d},\"max_k2\":{d},\"words\":{d}}}\n",.{size,trace_layer,r,rep,try cuda.Event.elapsedMs(a,b),different,nonfinite,ex.k2_gu[1],count});
    }
}
