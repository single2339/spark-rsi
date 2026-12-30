pub fn recordExpertRows(e: *const Engine, li: usize, kind: u8, x: u64, pick: u64, n: usize) !void {
    if (n==0 or n>512 or e.slots()!=7 or e.c.hidden!=5120) return error.BadFingerprintShape;
    const stride=e.c.hidden*2;
    const raw=try std.heap.page_allocator.alloc(u8,n*stride);
    defer std.heap.page_allocator.free(raw);
    var ids:[512*7]i32=undefined;
    try e.s.synchronize();
    try e.s.d.check(e.s.d.api.cuMemcpyDtoH_v2(raw.ptr,x,n*stride),"expert input identity");
    try e.s.d.check(e.s.d.api.cuMemcpyDtoH_v2(&ids,pick,n*28),"expert routes");
    var hashes:[512]u64=undefined;
    for(0..n) |j| hashes[j]=std.hash.Wyhash.hash(0,raw[j*stride..][0..stride]);
    var a:[5600]u8=undefined;
    var b:[20000]u8=undefined;
    const enc=std.base64.standard.Encoder;
    std.debug.print("{{\"rsi_moe_layer\":{d},\"kind\":{d},\"hash\":\"{s}\",\"pick\":\"{s}\"}}\n",
      .{li,kind,enc.encode(&a,std.mem.sliceAsBytes(hashes[0..n])),enc.encode(&b,std.mem.sliceAsBytes(ids[0..n*7]))});
}
