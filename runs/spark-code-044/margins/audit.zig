fn auditMargins(e:*const Engine, data:u64, request:usize, offset:usize, rows:usize, positions:usize, vocab:usize, group:usize) !void {
    const State=struct { var logits:[4]?[]f32=@splat(null); };
    const alloc=std.heap.page_allocator;
    if(request>=4 or vocab!=129280) return error.BadLogitShape;
    if(group==0 and offset==0) {
        if(State.logits[request]) |prior| alloc.free(prior);
        State.logits[request]=try alloc.alloc(f32,positions*vocab);
    }
    const reference=State.logits[request] orelse return error.MissingReference;
    if(reference.len!=positions*vocab or offset+rows>positions) return error.BadLogitShape;
    const ref=reference[offset*vocab..][0..rows*vocab];
    const values=if(group==0) ref else try alloc.alloc(f32,rows*vocab);
    defer if(group!=0) alloc.free(values);
    try e.s.synchronize();
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(values.ptr,data,values.len*4),"read vocabulary for margin audit");
    if(group==0) return;
    if((group==4 or group==5) and !std.mem.eql(u8,std.mem.sliceAsBytes(ref),std.mem.sliceAsBytes(values))) return error.ReferenceMismatch;
    for(0..rows) |j| {
        var max1:f64=-std.math.inf(f64);
        var max2:f64=max1;
        var ref_score:f64=max1;
        var lo:f64=std.math.inf(f64);
        var hi:f64=-lo;
        var top:usize=0;
        var ref_top:usize=0;
        for(values[j*vocab..][0..vocab],ref[j*vocab..][0..vocab],0..) |candidate,original,tok| {
            if(!std.math.isFinite(candidate) or !std.math.isFinite(original)) return error.NonfiniteLogit;
            const a:f64=candidate;
            const b:f64=original;
            if(a>max1) {max2=max1;max1=a;top=tok;} else max2=@max(max2,a);
            if(b>ref_score) {ref_score=b;ref_top=tok;}
            lo=@min(lo,b-a); hi=@max(hi,b-a);
        }
        const gap=max1-max2;
        const span=hi-lo;
        if(gap>span and top!=ref_top) return error.MarginViolation;
        std.debug.print("{{\"margin_group\":{d},\"request\":{d},\"position\":{d},\"candidate\":{d},\"reference\":{d},\"gap\":{d:.9},\"error_span\":{d:.9},\"strict\":{s}}}\n",.{group,request,offset+j,top,ref_top,gap,span,if(gap>span) "true" else "false"});
    }
}
