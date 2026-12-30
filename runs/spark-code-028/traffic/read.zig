const TrafficSegment = extern struct { ptr:u64, words:u64 };
var scanned_traffic=false;
fn scanOracleTraffic(e:*const prompt.Engine, alloc:std.mem.Allocator) !void {
    if (scanned_traffic) return;
    const masks=TRAFFIC_MASKS;
    const expected_expert=EXPERT_BYTES;
    const expected_dense=DENSE_BYTES;
    const tiles=32;
    const warps=8;
    const items=try alloc.alloc(TrafficSegment,40*(3*385+8));
    defer alloc.free(items);
    var ends:[41]usize=@splat(0);
    var n:usize=0;
    var total:u64=0;
    try e.s.synchronize();
    for (0..40) |li| {
        const layer=e.w.layers[li];
        const ex=layer.experts;
        if(ex.count!=385) return error.ReadShape;
        var expert:u64=0;
        for ([_]u64{ex.gate_ptr,ex.up_ptr,ex.down_ptr},[_]u64{ex.gate_k2,ex.up_k2,ex.down_k2},0..) |table,width_table,j| {
            var ptrs:[385]u64=undefined;
            var widths:[385]u32=undefined;
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(&ptrs,table,@sizeOf(@TypeOf(ptrs))),"expert pointers");
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(&widths,width_table,@sizeOf(@TypeOf(widths))),"expert widths");
            for (ptrs,widths,0..) |ptr,width,id| {
                if (masks[li][id/8] & (@as(u8,1)<<@intCast(id%8))==0) continue;
                const dims:u64=if(j==2) @as(u64,ex.down_k)*ex.down_n else @as(u64,ex.dims)*ex.width;
                const bytes=dims*width/16;
                if(ptr==0 or width<2 or width>16 or (ptr|bytes)%16!=0) return error.BadWeight;
                items[n]=.{.ptr=ptr,.words=bytes/16}; n+=1; expert+=bytes;
            }
        }
        var dense:u64=0;
        for ([_]weights.Linear{layer.wq_a,layer.wq_b,layer.wkv,layer.wo_b}++layer.wo_a) |q| {
            const bytes=@as(u64,q.k)*q.n*q.k2/16;
            if(q.words==0 or (q.words|bytes)%16!=0 or bytes==0) return error.BadWeight;
            items[n]=.{.ptr=q.words,.words=bytes/16}; n+=1; dense+=bytes;
        }
        if(expert!=expected_expert[li] or dense!=expected_dense[li]) return error.ByteMismatch;
        ends[li+1]=n;
        total+=expert+dense;
    }
    var mod=try cuda.Module.load(e.d,@embedFile("read.cubin")); defer mod.unload();
    const kernel=try mod.function("read_weights");
    var addr=try cuda.DeviceBuffer.alloc(e.d,n*@sizeOf(TrafficSegment)); defer addr.free();
    const stride=tiles*warps*@sizeOf(u32);
    var hashes=try cuda.DeviceBuffer.alloc(e.d,n*stride); defer hashes.free();
    try e.d.check(e.d.api.cuMemcpyHtoD_v2(addr.ptr,items.ptr,n*@sizeOf(TrafficSegment)),"upload intervals");
    const ref=try alloc.alloc(u32,n*tiles*warps); defer alloc.free(ref);
    const observed=try alloc.alloc(u32,ref.len); defer alloc.free(observed);
    var start=try cuda.Event.init(e.d,true); defer start.deinit();
    var stop=try cuda.Event.init(e.d,true); defer stop.deinit();
    const arms=[_]usize{1,40,1,40,40,1,40,1,1,40};
    for (arms,0..) |launches,rep| {
        // Distinct sentinels make unwritten checksum locations differ on replay.
        try e.d.check(e.d.api.cuMemsetD32Async(hashes.ptr,@intCast(rep),ref.len,e.s.handle),"initialize checksums");
        try start.record(e.s);
        for(0..launches) |j| {
            const lo=ends[j];const hi=if(launches==1) n else ends[j+1];
            var args:cuda.Args=.{};
            args.add(addr.ptr+lo*@sizeOf(TrafficSegment)); args.add(hashes.ptr+lo*stride);
            try cuda.launch.launch(kernel,.{.grid=.{.x=tiles,.y=@intCast(hi-lo)},.block=.{.x=warps*32}},e.s,&args);
        }
        try stop.record(e.s);try e.s.synchronize();
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(observed.ptr,hashes.ptr,ref.len*@sizeOf(u32)),"read all checksums");
        if(rep==0) @memcpy(ref,observed) else if(!std.mem.eql(u32,ref,observed)) return error.BadChecksum;
        std.debug.print("{{\"traffic_pass\":{d},\"launches\":{d},\"bytes\":{d},\"segments\":{d},\"checksums\":{d},\"ms\":{d:.5}}}\n",.{rep,launches,total,n,ref.len,try cuda.Event.elapsedMs(start,stop)});
    }
    scanned_traffic=true;
}
