const scan_masks = MASKS;
const ScanSpan = extern struct { ptr:u64, words:u64 };
fn addLinear(spans:*std.ArrayList(ScanSpan),gpa:std.mem.Allocator,l:weights.Linear) !void {
    const bytes=@as(u64,l.k)*l.n*l.k2/16;
    if (bytes==0 or (bytes|l.words)%16!=0) return error.BadScanSpan;
    try spans.append(gpa,.{.ptr=l.words,.words=bytes/16});
}
fn scanBatch(m:*Model) !void {
    const Image=struct { const aligned align(8)=@embedFile("read.cubin").*; };
    const d=m.ctx.d;
    const s=m.stream;
    const gpa=m.gpa;
    var module=try cuda.Module.load(d,&Image.aligned);
    defer module.unload();
    const read=try module.function("read_weights");
    const fold=try module.function("fold_segments");
    var scratch=try cuda.DeviceBuffer.alloc(d,1200*32*8*4);
    defer scratch.free();
    for (scan_masks,0..) |mask,case| {
        for (0..2) |split| {
            var spans:std.ArrayList(ScanSpan)=.empty;defer spans.deinit(gpa);
            var lengths:[80]usize=undefined;
            var experts:u64=0;
            const waves=1+split;
            for (0..waves) |wave| for (m.w.layers,0..) |lay,l| {
                if (l>=40) return error.WrongModel;
                const before=spans.items.len;
                const ex=lay.experts;
                for ([_]u64{ex.gate_ptr,ex.up_ptr,ex.down_ptr},[_]u64{ex.gate_k2,ex.up_k2,ex.down_k2},0..) |ptr,width,j| {
                    var address:[385]u64=undefined;
                    var bits:[385]u32=undefined;
                    try d.check(d.api.cuMemcpyDtoH_v2(&address,ptr,385*8),"expert pointers");
                    try d.check(d.api.cuMemcpyDtoH_v2(&bits,width,385*4),"expert widths");
                    for (0..385) |id| {
                        const bit=@as(u8,1)<<@intCast(id%8);
                        const taken=if(split==0) mask[l][0][id/8]|mask[l][1][id/8] else mask[l][wave][id/8];
                        if(taken & bit==0) continue;
                        const elems=if(j==2) @as(u64,ex.down_k)*ex.down_n else @as(u64,ex.dims)*ex.width;
                        const bytes=elems*bits[id]/16;
                        if (bytes==0 or (bytes|address[id])%16!=0) return error.BadScanSpan;
                        try spans.append(gpa,.{.ptr=address[id],.words=bytes/16});
                        experts+=bytes;
                    }
                }
                try addLinear(&spans,gpa,lay.wq_a);
                try addLinear(&spans,gpa,lay.wq_b);
                try addLinear(&spans,gpa,lay.wkv);
                for (lay.wo_a[0..lay.groups]) |lv| try addLinear(&spans,gpa,lv);
                try addLinear(&spans,gpa,lay.wo_b);
                if(l==39) try addLinear(&spans,gpa,m.w.head);
                lengths[wave*40+l]=spans.items.len-before;
            };
            var descriptors=try cuda.DeviceBuffer.alloc(d,spans.items.len*@sizeOf(ScanSpan));defer descriptors.free();
            try d.check(d.api.cuMemcpyHtoD_v2(descriptors.ptr,spans.items.ptr,descriptors.len),"weight spans");
            var digest=try cuda.DeviceBuffer.alloc(d,spans.items.len*4);defer digest.free();
            const host=try gpa.alloc(u32,spans.items.len);defer gpa.free(host);
            const expected=try gpa.alloc(u32,spans.items.len);defer gpa.free(expected);
            var bytes:u64=0;for(spans.items) |seg| bytes+=seg.words*16;
            var begin=try cuda.Event.init(d,true);defer begin.deinit();
            var end=try cuda.Event.init(d,true);defer end.deinit();
            for ([_]u32{32,16,32,32,16},0..) |tiles,rep| {
                var off:usize=0;
                try begin.record(s);
                for(lengths[0..waves*40]) |n| {
                    var a:cuda.Args=.{};
                    a.add(descriptors.ptr+off*@sizeOf(ScanSpan));
                    a.add(scratch.ptr);
                    try cuda.launch.launch(read,.{.grid=.{.x=tiles,.y=@intCast(n)},.block=.{.x=256}},s,&a);
                    var b:cuda.Args=.{};
                    b.add(scratch.ptr);b.add(digest.ptr+off*4);b.add(@as(i32,@intCast(tiles*8)));
                    try cuda.launch.launch(fold,.{.grid=.{.x=@intCast(n)},.block=.{.x=32}},s,&b);
                    off+=n;
                }
                try end.record(s);
                try s.synchronize();
                try d.check(d.api.cuMemcpyDtoH_v2(host.ptr,digest.ptr,digest.len),"full segment checksums");
                if(rep==0) @memcpy(expected,host) else if (!std.mem.eql(u32,expected,host)) return error.ScanDigestMismatch;
                std.debug.print("{{\"rsi_scan\":{d},\"split\":{d},\"tiles\":{d},\"rep\":{d},\"bytes\":{d},\"experts\":{d},\"segments\":{d},\"ms\":{d:.5}}}\n",
                    .{case,split,tiles,rep,bytes,experts,off,try cuda.Event.elapsedMs(begin,end)});
            }
        }
    }
}
