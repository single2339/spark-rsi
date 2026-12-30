// CUDA driver ABI for CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW (1).
const SharedWindow = extern struct {
    base: u64, bytes: usize, hit_ratio: f32 = 1, hit: c_int = 2, miss: c_int = 0,
};
const WindowAttribute = extern struct {
    id: c_uint = 1, pad: c_uint = 0,
    value: extern union { window: SharedWindow, storage: [64]u8 },
};
comptime {
    if (@sizeOf(WindowAttribute) != @sizeOf(cuda.abi.LaunchAttribute) or
        @alignOf(WindowAttribute) != @alignOf(cuda.abi.LaunchAttribute) or
        @offsetOf(WindowAttribute,"value") != @offsetOf(cuda.abi.LaunchAttribute,"value")) @compileError("CUDA launch attribute ABI");
}

fn reserveSharedWindow(d: *const cuda.Driver) usize {
    var lib = d.lib;
    const Set = *const fn(c_int,usize) callconv(.c) c_int;
    const Get = *const fn(*usize,c_int) callconv(.c) c_int;
    const get = lib.lookup(Get,"cuCtxGetLimit") orelse return 0;
    const set = lib.lookup(Set,"cuCtxSetLimit") orelse return 0;
    const limit = 6; // CU_LIMIT_PERSISTING_L2_CACHE_SIZE
    var bytes:usize=0;
    if(get(&bytes,limit)!=0) return 0;
    const requested=4*1024*1024;
    if(bytes<requested) {
        if(set(limit,requested)!=0 or get(&bytes,limit)!=0) return 0;
    }
    return @min(bytes,requested);
}

// The policy is attached to this launch only. The fused gate/up kernel hints gate only.
fn launchShared(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: usize, args: *cuda.Args,
    weights_span: [2]u64, capacity:usize) !void {
    if(weights_span[0]==0 or weights_span[1]==0 or weights_span[1]>capacity)
        return launch(f,s,grid,block,args);
    var attr=std.mem.zeroes(WindowAttribute);
    attr.id=1;
    attr.value.window=.{.base=weights_span[0],.bytes=weights_span[1]};
    const cfg:cuda.abi.LaunchConfig=.{.grid_x=@intCast(grid[0]),.grid_y=@intCast(grid[1]),.grid_z=@intCast(grid[2]),
        .block_x=@intCast(block),.block_y=1,.block_z=1,.shared_bytes=0,.stream=s.handle,.attrs=@ptrCast(&attr),.num_attrs=1};
    try s.d.check(s.d.api.cuLaunchKernelEx(&cfg,f.handle,args.pointers(),null),"shared expert access policy");
    cuda.launch.count+=1;
    const Notice=struct {var seen=std.atomic.Value(bool).init(false);};
    if(!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic))
        std.debug.print("rsi shared expert L2 window {d} capacity {d}\n",.{weights_span[1],capacity});
}
