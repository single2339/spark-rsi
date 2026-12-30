pub fn checkSlot(k:*const Kernels,s:cuda.Stream,ex:weights.Experts,sc:DecodeScratch,x:u64,pick:u64,wts:u64,reference:u64,r:usize,limit:f32,li:usize) !void {
    if(r==0 or r>20 or sc.slots!=7 or ex.dims!=5120 or ex.count!=385) return error.SlotShape;
    const count=r*7;
    const words=r*ex.dims;
    const d=s.d;
    const alloc=std.heap.page_allocator;
    const base=try alloc.alloc(u32,words);defer alloc.free(base);
    const tmp=try alloc.alloc(u32,words);defer alloc.free(tmp);
    var test_out=try cuda.DeviceBuffer.alloc(d,words*4);defer test_out.free();
    var private_w=try cuda.DeviceBuffer.alloc(d,count*4);defer private_w.free();
    var ids:[140]i32=undefined;var original:[140]f32=undefined;var equal:[140]u8=@splat(0);
    try s.synchronize();
    try d.check(d.api.cuMemcpyDtoH_v2(&original,wts,count*4),"actual router coefficients");
    try d.check(d.api.cuMemcpyDtoH_v2(&ids,pick,count*4),"expert IDs");
    try d.check(d.api.cuMemcpyDtoH_v2(base.ptr,reference,words*4),"untouched local projection");
    for(base)|v| if(v&0x7fffffff>=0x7f800000) return error.BadBase;
    var zeros:usize=0;
    for(original[0..count])|v| { if(!std.math.isFinite(v)) return error.BadWeight; if(v==0) zeros+=1; }
    for(0..8) |trial| {
        var copy=original;
        if(trial>0) for(0..r) |row| { copy[row*7+trial-1]=0; };
        try d.check(d.api.cuMemcpyHtoD_v2(private_w.ptr,&copy,count*4),"private coefficients");
        try d.check(d.api.cuCtxSynchronize(),"wait for private coefficients");
        var received:[140]f32=undefined;
        try d.check(d.api.cuMemcpyDtoH_v2(&received,private_w.ptr,count*4),"read back private coefficients");
        if(!std.mem.eql(u8,std.mem.sliceAsBytes(copy[0..count]),std.mem.sliceAsBytes(received[0..count]))) return error.CoefficientUploadMismatch;
        try decode(k,s,ex,sc,x,ex.dims,pick,private_w.ptr,test_out.ptr,r,limit);
        try s.synchronize();
        try d.check(d.api.cuMemcpyDtoH_v2(tmp.ptr,test_out.ptr,words*4),"ablation projection");
        if(trial==0) {
            if(!std.mem.eql(u32,base,tmp)) return error.LocalProjectionReplayMismatch;
        } else {
            for(0..r) |row| {
                const i=row*ex.dims;
                equal[row*7+trial-1]=@intFromBool(std.mem.eql(u32,base[i..][0..ex.dims],tmp[i..][0..ex.dims]));
            }
        }
    }
    var a:[800]u8=undefined;var b:[195]u8=undefined;
    const enc=std.base64.standard.Encoder;
    std.debug.print("{{\"slot_layer\":{d},\"rows\":{d},\"zeros\":{d},\"ids\":\"{s}\",\"equal\":\"{s}\"}}\n",.{li,r,zeros,enc.encode(&a,std.mem.sliceAsBytes(ids[0..count])),enc.encode(&b,equal[0..count])});
}
