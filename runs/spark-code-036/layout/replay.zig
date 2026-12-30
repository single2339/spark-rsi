pub var trace_layer: usize = 0;
var layout_functions: ?[3]cuda.Function = null;
fn replayGate(k: *const Kernels,s: cuda.Stream,original: cuda.Function,args: *cuda.Args,sc: *const Scratch,r: usize,d: usize,i: usize,n: usize,cfg: [4]usize,ex: weights.Experts) !void {
    if(k.codebook!=2 or d!=5120 or i!=1152 or ex.count!=385 or sc.slots!=7 or cfg[1]!=4 or cfg[2]!=4) return error.UnsupportedReplay;
    if(layout_functions==null) {
        const module=try cuda.Module.load(s.d,@embedFile("read.cubin"));
        layout_functions=.{try module.function("layout_stock"),try module.function("layout_blocked"),try module.function("layout_pack")};
    }
    try s.synchronize();
    var down:u64=0;
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(&down,ex.down_ptr,8),"first down matrix");
    if(down<=ex.trellis or down-ex.trellis>3*1024*1024*1024) return error.BadTrellisExtent;
    const bytes=down-ex.trellis;
    var buffer=try cuda.DeviceBuffer.alloc(s.d,bytes);
    defer buffer.free();
    var table=try cuda.DeviceBuffer.alloc(s.d,2*ex.count*8);
    defer table.free();
    var pack:cuda.Args=.{};
    for([_]u64{ex.trellis,buffer.ptr,ex.gate_ptr,ex.up_ptr,ex.gate_k2,ex.up_k2,table.ptr}) |v| pack.add(v);
    for([_]usize{ex.count,d/16,i/16}) |v| i32a(&pack,v);
    var a=try cuda.Event.init(s.d,true);
    defer a.deinit();
    var b=try cuda.Event.init(s.d,true);
    defer b.deinit();
    try a.record(s);
    try launch(layout_functions.?[2],s,.{32,ex.count,2},256,&pack);
    try b.record(s);
    try s.synchronize();
    const pack_ms=try cuda.Event.elapsedMs(a,b);
    var blocked:cuda.Args=.{};
    for([_]u64{sc.xg,sc.xu,table.ptr,table.ptr+ex.count*8,ex.gate_k2,ex.up_k2,sc.ids,sc.count,sc.members,sc.z}) |v| blocked.add(v);
    for([_]usize{d,i,r*sc.slots,cfg[2],cfg[1],memberStride(r),sc.slots,n}) |v| i32a(&blocked,v);
    blocked.add(sc.work_gu);
    const words=2*r*sc.slots*i;
    const alloc=std.heap.page_allocator;
    const ref=try alloc.alloc(u32,words);
    defer alloc.free(ref);
    const tmp=try alloc.alloc(u32,words);
    defer alloc.free(tmp);
    // Obtain reference once. Rotate the first timed variant between layers, reverse for the second half.
    try launch(original,s,.{1,i/mma_cols,n*2},256,args);
    try s.synchronize();
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(ref.ptr,sc.z,words*4),"reference output");
    const fns=[_]cuda.Function{original,layout_functions.?[0],layout_functions.?[1]};
    for([_]usize{0,1,2,2,1,0},0..) |v,rep| {
        const arm=(v+trace_layer)%3;
        try s.d.check(s.d.api.cuMemsetD32Async(sc.z,0x7fc00001,words,s.handle),"poison output");
        try a.record(s);
        try launch(fns[arm],s,.{1,i/mma_cols,n*2},256,if(arm==2) &blocked else args);
        try b.record(s);
        try s.synchronize();
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(tmp.ptr,sc.z,words*4),"check gate output");
        var different:usize=0;
        var invalid:usize=0;
        for(tmp,ref) |x,y| {
            different+=@intFromBool(x!=y);
            invalid+=@intFromBool(!std.math.isFinite(@as(f32,@bitCast(x))));
        }
        std.debug.print("{{\"layout_arm\":{d},\"layer\":{d},\"rep\":{d},\"rows\":{d},\"ms\":{d:.6},\"words\":{d},\"different\":{d},\"invalid\":{d},\"packed_bytes\":{d},\"pack_ms\":{d:.6}}}\n",.{arm,trace_layer,rep,r,try cuda.Event.elapsedMs(a,b),words,different,invalid,bytes,pack_ms});
    }
    try launch(original,s,.{1,i/mma_cols,n*2},256,args);
}
