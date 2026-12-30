"""Add an exclusive CUDA stream clock to 023's grouped prefill for diagnostic runs."""
import difflib,hashlib,json
from pathlib import Path
from spark_rsi.engine_code import compose_patch
from spark_rsi.evolve import write_json
r=Path(__file__).parent
f='zig/src/families/dsv41/model.zig'
src=(r.parent/'parent-src'/f).read_text()
start=src.index('    pub fn fillGroup(');end=src.index('    /// The prompt',start)
body=src[start:end]
def once(a,b):
    global body
    assert body.count(a)==1,a
    body=body.replace(a,b)
setup="""        const Clock = struct {
            events: []cuda.Event,
            kinds: []usize,
            count: usize = 0,
            fn mark(self: *@This(), stream: cuda.Stream, kind: usize) !void {
                self.kinds[self.count] = kind;
                try self.events[self.count].record(stream);
                self.count += 1;
            }
        };
        const capacity = 3 + c.layers * (inputs.len * 7 + 2);
        const clock_events = try m.gpa.alloc(cuda.Event, capacity);
        defer m.gpa.free(clock_events);
        var ready: usize = 0;
        defer for (clock_events[0..ready]) |*ev| ev.deinit();
        for (clock_events) |*ev| {
            ev.* = try cuda.Event.init(e.d, true);
            ready += 1;
        }
        const kinds = try m.gpa.alloc(usize, capacity);
        defer m.gpa.free(kinds);
        var clock = Clock{ .events = clock_events, .kinds = kinds };
        try clock.mark(e.s, 0);
"""
once('        var arena =',setup+'        var arena =')
once('        for (0..c.layers) |li| {','        try clock.mark(e.s, 1);\n        for (0..c.layers) |li| {')
# The kind of each end event labels the interval after its predecessor.
for i,anchor in enumerate(['                if (m.dr != null) if (std.mem.indexOfScalar', '                try prompt.attnMixes', '                try prompt.attention','                try prompt.gather(e, ch, ch.pa','                try prompt.ffnMixes','                try prompt.routeMoe','                routed[j] ='],2):
    once(anchor,f'                try clock.mark(e.s, {i});\n'+anchor)
anchor='            {\n                try e.comm.lib.check(e.comm.lib.api.ncclGroupStart()'
once(anchor,'            try clock.mark(e.s, 9);\n'+anchor)
anchor='            for (states) |*state| prompt.endLayer'
once(anchor,'            try clock.mark(e.s, 10);\n'+anchor)
tail="""        try clock.mark(e.s, 11);
        try m.stream.synchronize();
        var sums = [_]f64{0} ** 12;
        for (1..clock.count) |k| sums[clock.kinds[k]] += try cuda.Event.elapsedMs(clock.events[k-1], clock.events[k]);
        const elapsed = try cuda.Event.elapsedMs(clock.events[0], clock.events[clock.count-1]);
        std.debug.print("{{\\"prefill_clock_rows\\":{d},\\"inputs\\":{d},\\"events\\":{d},\\"total_ms\\":{d:.5},\\"exclusive_ms\\":[", .{total,inputs.len,clock.count,elapsed});
        for (sums[1..],0..) |ms,k| std.debug.print("{s}{d:.5}", .{if(k==0) "" else ",",ms});
        std.debug.print("]}}\\n", .{});
"""
# Zig version used on the deployment uses @splat for initialized arrays.
tail=tail.replace('var sums = [_]f64{0} ** 12;', 'var sums: [12]f64 = @splat(0);')
once('        try m.stream.synchronize();\n',tail)
changed=src[:start]+body+src[end:]
o=r/'edit';o.mkdir()
(o/'candidate.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),changed.splitlines(True),'a/'+f,'b/'+f)))
write_json(o/'proposal.json',dict(phase='exclusive-prefill-clock',file=f,source_sha256=hashlib.sha256(src.encode()).hexdigest(),hypothesis='Measure exclusive stream intervals for grouped prefill in incumbent 023.'))
compose_patch(Path('domains/spark/patches/grouped-gather-adaptive-draft'),o,Path('runs/spark-code-001/upstream'),r/'service')
