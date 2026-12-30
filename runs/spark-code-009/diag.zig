pub var trace_layer: usize = 0;
pub var trace_group: usize = 0;

fn profileDown(k: *const Kernels, s: cuda.Stream, ex: weights.Experts, sc: Scratch, pick: u64, wts: u64, out: u64, r: usize, n_gu: usize, n_d: usize, maxm: usize) !void {
    const slots = sc.slots;
    const p = r * slots;
    const i = ex.width;
    const d = ex.dims;
    const ri = range(ex.k2_d[0], ex.k2_d[1]);
    const down = k.rows[ri] orelse return error.MissingKernel;
    if (d!=5120 or i!=1152 or slots!=7 or ex.count!=385 or r>512) return error.TraceShape;
    try s.synchronize();
    const alloc = std.heap.page_allocator;
    const ids = try alloc.alloc(i32,p);
    defer alloc.free(ids);
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(ids.ptr,pick,p*4),"read picks");
    var counts: [385]u32 = @splat(0);
    for (ids) |id| {
        if (id<0 or id>=385) return error.BadExpert;
        counts[@intCast(id)]+=1;
    }
    var total:u64=0;
    var unique:usize=0;
    var hist:[5]usize=@splat(0);
    for(counts) |n| {
        if (n==0) continue;
        unique+=1;
        hist[if(n<=4) @as(usize,0) else if(n<=8) 1 else if(n<=16) 2 else if(n<=32) 3 else 4]+=1;
    }
    var accesses: [49]u8=@splat(0);
    for(counts,0..) |n,j| if(n!=0) {accesses[j/8]|=@as(u8,1)<<@intCast(j%8);};
    var enc:[68]u8=undefined;
    for ([_]u64{ex.gate_k2,ex.up_k2,ex.down_k2},0..) |table,j| {
        var widths:[385]u32=undefined;
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(&widths,table,385*4),"read widths");
        const dims:u64=if(j==2) @as(u64,ex.down_k)*ex.down_n else @as(u64,d)*i;
        for(widths,counts) |w,n| if(n>0) { total+=dims*w/16; };
    }
    std.debug.print("{{\"prefill_access\":{d},\"group\":{d},\"rows\":{d},\"unique\":{d},\"bytes\":{d},\"mask\":\"{s}\",\"bins\":[{d},{d},{d},{d},{d}]}}\n",.{trace_layer,trace_group,r,unique,total,std.base64.standard.Encoder.encode(&enc,&accesses),hist[0],hist[1],hist[2],hist[3],hist[4]});
    const words = r*d;
    const gold = try alloc.alloc(u32,words); defer alloc.free(gold);
    const got = try alloc.alloc(u32,words); defer alloc.free(got);
    var a=try cuda.Event.init(s.d,true); defer a.deinit();
    var b=try cuda.Event.init(s.d,true); defer b.deinit();
    // Keep an original at both ends and balance the two alternatives within each layer.
    const order = if (trace_layer%2==0) [_]u8{0,2,6,6,2,0} else [_]u8{0,6,2,2,6,0};
    for (order,0..) |kb,rep| {
        var args:cuda.Args=.{};
        for ([_]u64{sc.xd,sc.xd,ex.down_ptr,ex.down_ptr,ex.down_k2,ex.down_k2,sc.ids,sc.count,sc.members,sc.z}) |v| args.add(v);
        if(kb==0){
            for ([_]usize{i,d,p,1,maxm,slots,n_d}) |v| i32a(&args,v);
            args.add(sc.work_d);
        } else {
            for ([_]usize{i,d,p,1,4,maxm,slots,n_gu}) |v| i32a(&args,v);
            args.add(sc.work_gu);
        }
        try a.record(s);
        if(kb==0) {
            try launch(down,s,.{1,d/128,n_d},128,&args);
        } else {
            const f = k.down_mma[ri][@intFromBool(kb==6)] orelse return error.MissingKernel;
            try cuda.launch.launch(f,.{.grid=.{.x=1,.y=@intCast(d/64),.z=@intCast(n_gu)},.block=.{.x=256},.shared=if(kb==6) 64512 else 0},s,&args);
        }
        try b.record(s);
        args=.{};
        for ([_]u64{ sc.z,pick,ex.svh_d,sc.no_y,wts,0,out }) |v| args.add(v);
        for ([_]usize{ p,d,1,ex.count,slots,0 }) |v| i32a(&args,v);
        try launch(k.down_combine,s,.{r,d/128,1},32*slots,&args);
        try s.synchronize();
        const target = if(rep==0) gold else got;
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(target.ptr,out,words*4),"read outputs");
        var different:usize=0;
        var bad:usize=0;
        var max_abs:f32=0;
        for(target,gold) |x,y| {
            const xx:f32=@bitCast(x);const yy:f32=@bitCast(y);
            if(!std.math.isFinite(xx) or !std.math.isFinite(yy)){bad+=1;continue;}
            if(x!=y) different+=1;
            max_abs=@max(max_abs,@abs(xx-yy));
        }
        std.debug.print("{{\"down_replay\":{d},\"rep\":{d},\"kb\":{d},\"ms\":{d:.6},\"words\":{d},\"different\":{d},\"nonfinite\":{d},\"max_abs\":{d:.9}}}\n",.{trace_layer,rep,kb,try cuda.Event.elapsedMs(a,b),words,different,bad,max_abs});
    }
}
