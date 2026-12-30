const std = @import("std");
const cfg = @import("config.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");
const engram_aio = @import("engram_aio.zig");

const Group = struct { t: engram_io.Table, ids: []i64, weights: []u8, scales: []u8, expected_w: []u8, expected_s: []u8 };
fn load(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io,path,a,.limited(1<<26));
}
fn ioBytes() !u64 {
    const fd = std.c.open("/proc/self/io", .{.ACCMODE=.RDONLY,.CLOEXEC=true});
    if(fd<0)return error.NoIOStatistics;
    defer _=std.c.close(fd);
    var buf:[2048]u8=undefined;
    const n=std.c.read(fd,&buf,buf.len);
    if(n<=0)return error.NoIOStatistics;
    const data=buf[0..@intCast(n)];
    var lines=std.mem.tokenizeScalar(u8,data,'\n');
    while(lines.next()) |line| if(std.mem.startsWith(u8,line,"read_bytes: ")) return std.fmt.parseInt(u64,line[12..],10);
    return error.NoIOStatistics;
}
pub fn main(init: std.process.Init) !void {
    const a=init.arena.allocator(); const io=init.io;
    const args=try init.minimal.args.toSlice(a);
    const rank=try std.fmt.parseInt(usize,args[1],10);
    const spec=struct {multipliers:[2][4]i64};
    const kit=try std.json.parseFromSliceLeaky(spec,a,try load(a,io,"/hf/tensorfold-dsv41/kit-abe07c7d/kit/engram.json"),.{.ignore_unknown_fields=true});
    const mapping=try std.json.parseFromSliceLeaky([]i32,a,try load(a,io,"/hf/tensorfold-dsv41/ms-1e8f3/dsv41_token_map.json"),.{});
    var why: cfg.Why=.{};
    const model=try cfg.parse(a,try load(a,io,"/hf/hub/models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/snapshots/ms-1e8f3e6911db02df/config.json"),&why);
    const hasher=engram.Hasher.init(model,mapping,kit.multipliers);
    const prompts=try std.json.parseFromSliceLeaky([][]i32,a,try load(a,io,args[2]),.{});
    var tables=try engram_io.Tables.open(init.gpa,io,"/engram"); defer tables.close();
    const aio=try engram_aio.Aio.init(init.gpa,io,4096); defer aio.deinit();
    const two=if (args.len==4) try engram_aio.Aio.init(init.gpa,io,4096) else null; defer if(two) |q| q.deinit();
    var groups=try std.ArrayList(Group).initCapacity(a,prompts.len*hasher.layers);
    const cols=hasher.cols(); const k=cols/2;
    for(model.engram_layers.slice(),0..) |li,l| {
        const t=tables.layers.get(li) orelse return error.MissingLayer;
        if(t.fd_wd<0 or t.fd_sd<0)return error.ExpectedDirectIO;
        for(prompts) |p| {
            const all=try a.alloc(i64,p.len*hasher.layers*cols);
            hasher.hashes(p,0,p.len,all);
            const ids=try a.alloc(i64,p.len*k);
            for(0..p.len) |r| @memcpy(ids[r*k..][0..k],all[(r*hasher.layers+l)*cols+rank*k..][0..k]);
            const w=try a.alloc(u8,ids.len*t.row_w); const s=try a.alloc(u8,ids.len*t.row_s);
            const truth_w=try a.alloc(u8,w.len); const truth_s=try a.alloc(u8,s.len);
            try nativeGather(aio,two,t,ids,truth_w,truth_s);
            groups.appendAssumeCapacity(.{.t=t,.ids=ids,.weights=w,.scales=s,.expected_w=truth_w,.expected_s=truth_s});
        }
    }
    // Alternate adjacent pairs after both paths have been warmed.
    for(0..18) |i| {
        const compact=(i%4==1 or i%4==2);
        var ns: i96=0;
        const h=aio.head+(if(two)|q| q.head else 0); const b=try ioBytes();
        var checked:usize=0;
        for(groups.items) |g| {
            @memset(g.weights,0xa5); @memset(g.scales,0x5a);
            const now=std.Io.Timestamp.now(io,.awake);
            if(compact) try compactGather(aio,two,g.t,g.ids,g.weights,g.scales) else try nativeGather(aio,two,g.t,g.ids,g.weights,g.scales);
            ns+=now.durationTo(std.Io.Timestamp.now(io,.awake)).nanoseconds;
            if(!std.mem.eql(u8,g.weights,g.expected_w) or !std.mem.eql(u8,g.scales,g.expected_s)) return error.ByteMismatch;
            checked+=g.weights.len+g.scales.len;
        }
        const bytes=(try ioBytes())-b;
        std.debug.print("{{\"i\":{d},\"compact\":{},\"ns\":{d},\"aio_reads\":{d},\"read_bytes\":{d},\"checked\":{d}}}\n",.{i,compact,ns,aio.head+(if(two)|q| q.head else 0)-h,bytes,checked});
    }
}
