pub const QBItem = struct { input: u64, reference: u64, rows: usize };
pub var qb_capture: ?QBItem = null;

pub fn qbReplay(e: *const Engine, ch: *Chunk, li: usize, items: []const QBItem,
                packed_input: u64, combined: u64, output: u64, total: usize) !void {
    const w=e.w.layers[li].wq_b;
    const k=e.w.layers[li].wq_a.n;
    const n=e.heads()*e.c.head_dim;
    const d=std.heap.page_allocator;
    const ref=try d.alloc(u16,total*n);
    defer d.free(ref);
    const got=try d.alloc(u16,total*n);
    defer d.free(got);
    try e.s.synchronize();
    var offset:usize=0;
    for(items) |q| {
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(ref[offset*n..].ptr,q.reference,q.rows*n*2),"reference wq_b");
        offset+=q.rows;
    }
    var start=try cuda.Event.init(e.d,true);
    defer start.deinit();
    var end=try cuda.Event.init(e.d,true);
    defer end.deinit();
    const order=[_]usize{0,1,1,0};
    for(order,0..) |a,rep| {
        const arm=(a+li)%2;
        try e.d.check(e.d.api.cuMemsetD32Async(output,0x7fc17fc1,total*n/2,e.s.handle),"poison wq_b");
        try start.record(e.s);
        var j:usize=0;
        offset=0;
        while(j<items.len) {
            const first=j;
            var rows=items[j].rows;
            j+=1;
            if (arm==1) while(j<items.len and rows+items[j].rows<=128) : (j+=1) { rows+=items[j].rows; };
            if (j==first+1) {
                try mmRows(e,ch,rows,w,items[first].input,k,output+offset*n*2,.bf16,n);
            } else {
                var pos:usize=0;
                for(items[first..j]) |q| {
                    try e.ops.copyRows(e.s,q.input,k*2,packed_input+pos*k*2,k*2,k*2,q.rows);
                    pos+=q.rows;
                }
                try mmRows(e,ch,rows,w,packed_input,k,combined,.bf16,n);
                pos=0;
                for(items[first..j]) |q| {
                    try e.ops.copyRows(e.s,combined+pos*n*2,n*2,output+(offset+pos)*n*2,n*2,n*2,q.rows);
                    pos+=q.rows;
                }
            }
            offset+=rows;
        }
        try end.record(e.s);
        try end.synchronize();
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(got.ptr,output,total*n*2),"observe wq_b");
        var diff:usize=0;
        var invalid:usize=0;
        for(ref,got) |x,y| {
            if(x!=y) diff+=1;
            if((x&0x7f80)==0x7f80 or (y&0x7f80)==0x7f80) invalid+=1;
        }
        std.debug.print("{{\"qb_layer\":{d},\"arm\":{d},\"rep\":{d},\"words\":{d},\"diff\":{d},\"invalid\":{d},\"ms\":{d:.6}}}\n",.{li,arm,rep,got.len,diff,invalid,try cuda.Event.elapsedMs(start,end)});
    }
}
