pub const QueryTrace = struct { x: u64, qa: u64, kv: u64 };
pub var query_trace: ?QueryTrace = null;
pub const QueryInput = struct { x: u64, n: usize };

fn queryPair(e: *const Engine, ch: *const Chunk, li: usize, n: usize, x: u64, qa: u64, kv: u64) !void {
    const lay = e.w.layers[li];
    const d = e.c.hidden;
    if (n <= 128) {
        try grouped(e, ch, n, &.{ lay.wq_a, lay.wkv }, &.{ x, x }, &.{ d, d }, &.{ qa, kv }, &.{ lay.wq_a.n, e.c.head_dim }, &.{ .bf16, .bf16 });
    } else {
        try mmRows(e, ch, n, lay.wq_a, x, d, qa, .bf16, lay.wq_a.n);
        try mmRows(e, ch, n, lay.wkv, x, d, kv, .bf16, e.c.head_dim);
    }
}

pub fn queryReplay(e: *const Engine, ch: *const Chunk, li: usize, items: []const QueryInput,
                   rows: usize, packed_x: u64, reference: u64, out: u64) !void {
    const lay = e.w.layers[li];
    const d = e.c.hidden;
    const qw = lay.wq_a.n;
    const kw = e.c.head_dim;
    const words = rows * (qw + kw);
    const alloc = std.heap.page_allocator;
    const ref = try alloc.alloc(u16,words);
    defer alloc.free(ref);
    const got = try alloc.alloc(u16,words);
    defer alloc.free(got);
    try e.s.synchronize();
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(ref.ptr,reference,words*2),"reference Q and KV");
    var start = try cuda.Event.init(e.d,true);
    defer start.deinit();
    var mid = try cuda.Event.init(e.d,true);
    defer mid.deinit();
    var proj = try cuda.Event.init(e.d,true);
    defer proj.deinit();
    var end = try cuda.Event.init(e.d,true);
    defer end.deinit();
    const controls = [_]usize{0,1,2,3};
    for (0..8) |rep| {
        const arm = controls[((if (rep<4) rep else 7-rep)+li)%4];
        try e.d.check(e.d.api.cuMemsetD32Async(out,0x7fc17fc1,words/2,e.s.handle),"poison Q/KV");
        try start.record(e.s);
        var off:usize=0;
        if (arm!=0) for (items) |it| {
            if (arm!=3 or it.n<=128)
                try e.ops.copyRows(e.s,it.x,d*2,packed_x+off*d*2,d*2,d*2,it.n);
            off+=it.n;
        };
        try mid.record(e.s);
        const kv = out + rows*qw*2;
        if (arm==0 or arm==3) {
            var j:usize=0;
            off=0;
            while (j<items.len) {
                const first=j;
                var n=items[j].n;
                j+=1;
                if (arm==3) while (j<items.len and n+items[j].n<=128) : (j+=1) { n+=items[j].n; };
                const x=if(arm==3 and n<=128) packed_x+off*d*2 else items[first].x;
                try queryPair(e,ch,li,n,x,out+off*qw*2,kv+off*kw*2);
                off+=n;
            }
            try proj.record(e.s);
        } else {
            try mmRows(e,ch,rows,lay.wq_a,packed_x,d,out,.bf16,qw);
            try proj.record(e.s);
            if (arm==2) {
                try mmRows(e,ch,rows,lay.wkv,packed_x,d,kv,.bf16,kw);
            } else {
                off=0;
                for (items) |it| {
                    try mmRows(e,ch,it.n,lay.wkv,it.x,d,kv+off*kw*2,.bf16,kw);
                    off+=it.n;
                }
            }
        }
        try end.record(e.s);
        try end.synchronize();
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(got.ptr,out,words*2),"observe Q and KV");
        var qdiff:usize=0;
        var kdiff:usize=0;
        var invalid:usize=0;
        for(ref,got,0..) |a,b,i| {
            if (a!=b) { if (i<rows*qw) qdiff+=1 else kdiff+=1; }
            if ((a&0x7f80)==0x7f80 or (b&0x7f80)==0x7f80) invalid+=1;
        }
        std.debug.print("{{\"query_layer\":{d},\"arm\":{d},\"rep\":{d},\"rows\":{d},\"words\":{d},\"qdiff\":{d},\"kdiff\":{d},\"invalid\":{d},\"ms\":{d:.6},\"pack_ms\":{d:.6},\"projection_ms\":{d:.6},\"rest_ms\":{d:.6}}}\n",.{li,arm,rep,rows,words,qdiff,kdiff,invalid,try cuda.Event.elapsedMs(start,end),try cuda.Event.elapsedMs(start,mid),try cuda.Event.elapsedMs(mid,proj),try cuda.Event.elapsedMs(proj,end)});
    }
}

