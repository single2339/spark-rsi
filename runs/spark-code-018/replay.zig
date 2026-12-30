pub var trace_layer: usize = 0;
var short_gate: ?[5]cuda.Function = null;
fn replayGate(k: *const Kernels, s: cuda.Stream, original: cuda.Function, args: *cuda.Args, sc: *const Scratch, r: usize, d: usize, i: usize, n: usize, cfg: [4]usize, ex: weights.Experts) !void {
    if (k.codebook != 2 or d != 5120 or i != 1152 or sc.slots != 7 or cfg[1] != 4 or cfg[2] != 4) return error.UnsupportedReplay;
    if (short_gate == null) {
        const module = try cuda.Module.load(s.d, @embedFile("read.cubin"));
        short_gate = .{ try module.function("gate16"), try module.function("gateMixed"), try module.function("gateSparse"), try module.function("gateDense"), try module.function("gateDirect") };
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
    const order = switch(trace_layer%4) {
        0 => [_]u32{0,16,1,3,2,2,3,1,16,0},
        1 => [_]u32{0,1,2,16,3,3,16,2,1,0},
        2 => [_]u32{0,2,3,1,16,16,1,3,2,0},
        else => [_]u32{0,3,16,2,1,1,2,16,3,0},
    };
    for (order,0..) |size,rep| {
        try s.d.check(s.d.api.cuMemsetD32Async(sc.z, 0x7fc00001, count, s.handle), "poison gate output");
        try a.record(s);
        if (size == 0) {
            try launch(original,s,.{1,i/mma_cols,n*2},256,args);
        } else if (size == 16) {
            try cuda.launch.launch(short_gate.?[0],.{.grid=.{.x=4,.y=@intCast(i/128),.z=@intCast(n*2)},.block=.{.x=128},.shared=3*(16*72*2+4*8*64*4)},s,args);
        } else if (size == 3) {
            try cuda.launch.launch(short_gate.?[4],.{.grid=.{.x=2,.y=@intCast(i/128),.z=@intCast(nc*2)},.block=.{.x=128},.shared=3*(16*72*2+4*8*64*4)},s,&compact);
        } else {
            const first:usize=if(size==1) 1 else 2;
            const last:usize=if(size==1) 2 else 4;
            for(first..last) |variant| {
                const tile:u32=if(variant==2) 16 else 32;
                try cuda.launch.launch(short_gate.?[variant],.{.grid=.{.x=1,.y=@intCast(i/128),.z=@intCast(nc*2)},.block=.{.x=128},.shared=2*(tile*72*2+4*8*64*4)},s,&compact);
            }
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
