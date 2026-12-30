pub const ThinRoute = struct {
    // One serving rank per process and one eager compute stream in this diagnostic.
    pub var active=false;
    var generation:usize=0;
    pub fn next() void {
        const modes=[_]bool{ false,true,false,true,true,false,false,true };
        active=modes[generation%modes.len];
        std.debug.print("{{\"thin_group\":{d},\"thin\":{d}}}\n",.{generation,@intFromBool(active)});
        generation+=1;
    }
    var module:?cuda.Module=null;
    var fun:?cuda.Function=null;
    var workspace:?cuda.DeviceBuffer=null;
    var prompt_calls:usize=0;
    var decode_calls:usize=0;
    pub fn pack(s:cuda.Stream,ids:u64,weights_ptr:u64,n:usize,is_prompt:bool) !void {
        if(!active) return;
        const cap=1024;
        if(n==0 or n>cap) return error.BadThinShape;
        if(fun==null) {
            const Image=struct {const bytes align(8)=@embedFile("read.cubin").*;};
            module=try cuda.Module.load(s.d,&Image.bytes);
            fun=try module.?.function("compact_routes");
            workspace=try cuda.DeviceBuffer.alloc(s.d,2*cap*5*4);
        }
        const p=workspace.?.ptr;
        const w=p+cap*5*4;
        var a:cuda.Args=.{};
        a.add(ids);a.add(weights_ptr);a.add(p);a.add(w);
        a.add(@as(i32,@intCast(n)));a.add(@as(i32,4));a.add(@as(i32,0));
        try cuda.launch.launch(fun.?,.{.grid=.{.x=@intCast((n+63)/64)},.block=.{.x=64}},s,&a);
        try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(ids,p,n*5*4,s.handle),"copy private thin expert IDs");
        try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(weights_ptr,w,n*5*4,s.handle),"copy private thin coefficients");
        const count=if(is_prompt) &prompt_calls else &decode_calls;
        if(count.*==0) std.debug.print("{{\"thin_route_prompt\":{d},\"slots\":5}}\n",.{@intFromBool(is_prompt)});
        count.*+=1;
    }
    pub fn sized(scratch:anytype) @TypeOf(scratch) {
        if(!active) return scratch;
        var smaller=scratch;smaller.slots=5;return smaller;
    }
};
