fn routerBytes(e: *const Engine, ch: *const Chunk, dst: []u8) !void {
    try e.s.synchronize();
    const n = ch.n * e.slots() * 4;
    const d = e.s.d;
    try d.check(d.api.cuMemcpyDtoH_v2(dst.ptr,ch.pick,n),"route IDs");
    try d.check(d.api.cuMemcpyDtoH_v2(dst[n..].ptr,ch.wts,n),"route weights");
    if (dst.len>2*n) try d.check(d.api.cuMemcpyDtoH_v2(dst[2*n..].ptr,ch.logits,dst.len-2*n),"router logits");
}

pub fn checkRouter(e: *const Engine,ch: *Chunk,li: usize) !void {
    const long=ch.n>tri.decode_rows;
    const bytes=ch.n*e.slots()*8 + (if(long) ch.n*e.c.experts*4 else @as(usize,0));
    const a=try std.heap.page_allocator.alloc(u8,bytes); defer std.heap.page_allocator.free(a);
    const b=try std.heap.page_allocator.alloc(u8,bytes); defer std.heap.page_allocator.free(b);
    try routerBytes(e,ch,a);
    try routeMoe(e,ch,li);
    try routerBytes(e,ch,b);
    if(!std.mem.eql(u8,a,b)) return error.RouterMismatch;
    std.debug.print("{{\"router_check\":{d},\"rows\":{d},\"long\":{d},\"bytes\":{d}}}\n",.{li,ch.n,@intFromBool(long),bytes});
}
