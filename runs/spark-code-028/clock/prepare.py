"""Time the same native four-request batch through natural completion with paired engine arms."""
from pathlib import Path
import json,difflib
r=Path(__file__).parent;run=r.parent;base=Path('runs/spark-code-024/parent-src');u=Path('runs/spark-code-001/upstream')
meta=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())
src={f:(base/f).read_text() for f in meta['source_files']}
fam='zig/src/families/dsv41/';e=fam+'exl3_experts.zig';m=fam+'model.zig';lanes=fam+'lanes_main.zig'
def once(f,a,b):
    assert src[f].count(a)==1,a
    src[f]=src[f].replace(a,b)
s=(run/'replay.zig').read_text()
a=s.index('    var shared_work');b=s.index('    var filter:',a)
s=(s[:a]+s[b:]).replace('    const count = p * d;\n','');s=s.replace('shared_work.ptr','sc.xg')
a=s.index('    var a = try cuda.Event');b=s.index('        if (bm == 0)',a)
s=s[:a]+'''    try group_events[trace_layer*2].record(s);
    const bm = active_bm;
'''+s[b:]
a=s.index('        try b.record(s);')
s=s[:a]+'''    try group_events[trace_layer*2+1].record(s);
}
'''
s=s.replace('pub var trace_layer:', '''pub var timing_groups: usize = 0;
pub var active_bm: u32 = 0;
var group_events: [80]cuda.Event = undefined;
pub fn startDownTiming(d: *const cuda.Driver) !void {
    for (&group_events,0..) |*ev,j| {
        ev.*=cuda.Event.init(d,true) catch |err| {
            for (group_events[0..j]) |*made| made.deinit();
            return err;
        };
    }
    const arms = [_]u32{0,ARM,0,ARM,ARM,0,ARM,0,0,ARM};
    active_bm=arms[timing_groups%arms.len];
    timing_groups+=1;
}
pub fn stopDownTiming() void {
    for (&group_events) |*ev| ev.deinit();
}
pub fn sumDownTiming() !f64 {
    var ms:f64=0;
    for (0..40) |li| ms+=try cuda.Event.elapsedMs(group_events[li*2],group_events[li*2+1]);
    return ms;
}
pub var trace_layer:''')
arm=json.loads((run/'train/result.json').read_text())['chosen']
if arm is None: arm='0'
s=s.replace('ARM',arm)
once(e,'    base: cuda.Module,','    codebook: u32,\n    base: cuda.Module,');once(e,'var k: Kernels = .{ .base','var k: Kernels = .{ .codebook = codebook, .base')
once(e,'pub const RoutedRows =',s+'\npub const RoutedRows =')
once(e,'    if (n_d > 0) try launch(down, s, .{ 1, d / 128, n_d }, 4 * 32, &a);','    try replayDown(k, s, down, &a, &sc, r, d, i, n_d, cd, ex);')
once(m,'                try exl3_experts.promptBatch','                exl3_experts.trace_layer = li;\n                try exl3_experts.promptBatch')
once(m,'        const Group = struct { ch: prompt.Chunk,','''        try m.stream.synchronize();
        try exl3_experts.startDownTiming(e.s.d);
        defer exl3_experts.stopDownTiming();
        const capture_start=m.now();
        const Group = struct { ch: prompt.Chunk,''')
a=src[m].index('        std.debug.print("{{\\"group_prefill')
src[m]=src[m][:a]+'''        const pf_elapsed=m.now()-capture_start;
        std.debug.print("{{\\"down_group\\":{d},\\"arm\\":{d},\\"down_ms\\":{d:.5},\\"prefill_ns\\":{d}}}\\n", .{exl3_experts.timing_groups,exl3_experts.active_bm,try exl3_experts.sumDownTiming(),pf_elapsed});
'''+src[m][a:]
once(lanes,'    while (finished < reqs.len) {','''    var batch_start:u64=0;
    while (finished < reqs.len) {''')
once(lanes,'        while (admitted < reqs.len and core.activeCount() + admitted - first < par) {','''        const idle = admitted == finished;
        if (idle) batch_start=m.now();
        while (idle and admitted < reqs.len and admitted-first < 4 and core.activeCount() + admitted-first < par) {''')
once(lanes,'        step_ns += m.now() - s0;','        const step_end=m.now();\n        step_ns += step_end - s0;')
once(lanes,'            j.stream.deinit(gpa);','''            if (finished==admitted and finished%4==0) std.debug.print("{{\\"natural_group\\":{d},\\"engine_ns\\":{d}}}\\n", .{finished/4,step_end-batch_start});
            j.stream.deinit(gpa);''')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((u/f).read_text().splitlines(True),src[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in src))
