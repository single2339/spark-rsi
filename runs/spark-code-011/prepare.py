from pathlib import Path
import tempfile,subprocess,difflib
p=Path(__file__).parent; source=Path('runs/spark-code-001/upstream')
parent=Path('domains/spark/patches/grouped-prefill-coalesce/candidate.patch').read_bytes()
f='zig/src/families/dsv41/round.zig'
orig=(source/f).read_text()
key='pub const Window = struct'
helpers='''const SweepProbe = struct { kernel: cuda.Function, data: cuda.DeviceBuffer, sink: cuda.DeviceBuffer };
var sweep_probe: ?SweepProbe = null;
const sweep_words: u32 = 32 * 1024 * 1024;
fn sweepCache(e: *const Engine) !void {
    const cfg = cuda.launch.Config{ .grid = .{ .x = 256 }, .block = .{ .x = 256 } };
    if (sweep_probe == null) {
        const module = try cuda.Module.load(e.d, @embedFile("read.cubin"));
        sweep_probe = .{ .kernel = try module.function("sweep_cache"), .data = try cuda.DeviceBuffer.alloc(e.d, sweep_words * 4),
                         .sink = try cuda.DeviceBuffer.alloc(e.d, 2048 * 4) };
        var init_args = cuda.Args{};
        init_args.add(sweep_probe.?.data.ptr);
        init_args.add(sweep_words);
        try cuda.launch.launch(try module.function("fill_noise"), cfg, e.s, &init_args);
    }
    const p = sweep_probe.?;
    var args = cuda.Args{};
    args.add(p.data.ptr);
    args.add(p.sink.ptr);
    args.add(sweep_words);
    try cuda.launch.launch(p.kernel, cfg, e.s, &args);
}

'''
call='try exl3_experts.decode(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);'
key2='    } else '+call
block='''    } else {
        var begin = try cuda.Event.init(e.d, true);
        defer begin.deinit();
        var end = try cuda.Event.init(e.d, true);
        defer end.deinit();
        try begin.record(e.s);
        CALL
        try end.record(e.s);
        try e.s.synchronize();
        const natural = try cuda.Event.elapsedMs(begin, end);
        const words = R * c.hidden;
        const gold = try std.heap.page_allocator.alloc(u32, words);
        defer std.heap.page_allocator.free(gold);
        const got = try std.heap.page_allocator.alloc(u32, words);
        defer std.heap.page_allocator.free(got);
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(gold.ptr, rd.pm, words * 4), "natural output");
        var ms: [4]f32 = undefined;
        var differences: usize = 0;
        for (0..4) |j| {
            const warm = (j == 1 or j == 2) != (li % 2 == 1);
            try sweepCache(e);
            if (warm) { CALL }
            try begin.record(e.s);
            CALL
            try end.record(e.s);
            try e.s.synchronize();
            ms[j] = try cuda.Event.elapsedMs(begin, end);
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(got.ptr, rd.pm, words * 4), "replay output");
            for (gold, got) |a, b| if (a != b) { differences += 1; };
        }
        if (differences != 0) return error.ReplayOutputsDiffer;
        std.debug.print("{{\\"cache_layer\\":{d},\\"rows\\":{d},\\"words\\":{d},\\"differences\\":{d},\\"natural_ms\\":{d:.6},\\"ms\\":[{d:.6},{d:.6},{d:.6},{d:.6}]}}\\n", .{li,R,words,differences,natural,ms[0],ms[1],ms[2],ms[3]});
    }'''.replace('CALL',call)
assert orig.count(key)==orig.count(key2)==1
# Infer the type used by the deployed CUDA launch API.
api=next(source.glob('zig/src/**/cuda/launch.zig')).read_text()
import re
arg=re.search(r'pub fn launch\(.*?,\s*\w+: (\w+),',api)
assert arg,api[:400]
helpers=helpers.replace('cuda.launch.Config{','cuda.launch.'+arg.group(1)+'{')
new=orig.replace(key,helpers+key).replace(key2,block)
delta=''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),fromfile='a/'+f,tofile='b/'+f)).encode()
assert ('+++ b/'+f+'\n').encode() not in parent
(p/'trace.patch').write_bytes(parent+delta)
