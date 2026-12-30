extern "c" fn fopen([*:0]const u8,[*:0]const u8) ?*anyopaque;
extern "c" fn fread([*]u8,usize,usize,*anyopaque) usize;
extern "c" fn fwrite([*]const u8,usize,usize,*anyopaque) usize;
extern "c" fn fclose(*anyopaque) c_int;
var lens_in:?*anyopaque=null;
pub fn openLens(idx:usize) bool {
    if(idx==0) lens_in=fopen("/tmp/rsi-lens-input.bin","rb");
    return lens_in!=null;
}
fn writeLens(file:*anyopaque, data:[]const u8) !void {
    if (fwrite(data.ptr,1,data.len,file)!=data.len) return error.LensWrite;
}
pub fn collectLens(e:*const Engine,ch:*const Chunk,tmp:u64,ws:VerificationHead,start:usize,idx:usize,slot:usize,depth:usize) !void {
    const file=fopen("/tmp/rsi-lens-capture.bin","ab") orelse return error.LensOpen;
    defer _=fclose(file);
    const c=e.c;
    if(c.hidden!=5120 or !ch.pending or start<ch.start or start>=ch.start+ch.n) return error.LensShape;
    try tri_basic.hcPost(e.t,ch.gm,ch.h,ch.post,ch.comb,tmp,e.world,ch.n,c.hidden);
    const first=start-ch.start;
    const header=[_]u32{@intCast(idx),@intCast(slot),@intCast(depth),@intCast(start),@intCast(ch.n-first)};
    try writeLens(file,std.mem.asBytes(&header));
    var pos=first;
    var host:[16*5120*2]u8=undefined;
    while(pos<ch.n){
        const rows:usize=@min(16,ch.n-pos);
        try tri_basic.collapseNorm(e.t,tmp+pos*c.hc*c.hidden*2,ch.pre+pos*c.hc*4,e.w.norm,ws.x,c.eps,rows,c.hidden);
        try e.s.synchronize();
        const bytes=rows*c.hidden*2;
        try e.s.d.check(e.s.d.api.cuMemcpyDtoH_v2(&host,ws.x,bytes),"lens input");
        try writeLens(file,host[0..bytes]);
        pos+=rows;
    }
}

pub fn testLens(e:*const Engine,ch:*Chunk,ws:VerificationHead,idx:usize,slot:usize,n:usize) !void {
    const file=lens_in orelse return error.LensOpen;
    const w=e.w.head;
    const vocab=w.n*e.world;
    var host:[16*5120]u16=undefined;
    for(0..13) |arm| {
        var header:[4]u32=undefined;
        if(fread(std.mem.asBytes(&header),1,16,file)!=16 or header[0]!=idx or header[1]!=slot or header[2]!=arm or header[3]!=n) return error.LensFileMismatch;
        var off:usize=0;
        while(off<n){
            const rows:usize=@min(16,n-off);
            const bytes=rows*5120*2;
            if(fread(std.mem.sliceAsBytes(host[0..rows*5120]).ptr,1,bytes,file)!=bytes) return error.LensRead;
            try e.s.synchronize();
            try e.s.d.check(e.s.d.api.cuMemcpyHtoD_v2(ws.x,&host,bytes),"calibrated input");
            try mmRows(e,ch,rows,w,ws.x,5120,ws.local,.fp32,w.n);
            try e.comm.allGather(ws.local,ws.rank_order,rows*w.n,.f32,e.s);
            for(0..e.world) |k| try e.ops.copyRows(e.s,ws.rank_order+k*rows*w.n*4,w.n*4,ws.row_order+k*w.n*4,vocab*4,w.n*4,rows);
            try e.ops.argmaxRows(e.s,ws.row_order,vocab,vocab,rows,ws.ids+off*4);
            off+=rows;
        }
        var ids:[640]u32=undefined; var buf:[3500]u8=undefined;
        try e.s.synchronize();
        try e.s.d.check(e.s.d.api.cuMemcpyDtoH_v2(&ids,ws.ids,n*4),"projected lens IDs");
        std.debug.print("{{\"lens_arm\":{d},\"batch\":{d},\"slot\":{d},\"tokens\":\"{s}\"}}\n",
            .{arm,idx,slot,std.base64.standard.Encoder.encode(&buf,std.mem.sliceAsBytes(ids[0..n]))});
    }
}
