from pathlib import Path
r=Path(__file__).parent
d=r/'src/zig/src/families/dsv41'
def edit(file, pairs):
 p=d/file
 s=p.read_text()
 for a,b in pairs:
    assert s.count(a)==1,a
    s=s.replace(a,b)
 p.write_text(s)
edit('prompt.zig',[('pub fn moe(','''pub fn moe(e: *const Engine, ch: *Chunk, li: usize) !void {
    try routeMoe(e, ch, li);
    try applyMoe(e, ch, li);
}

pub fn routeMoe('''),('    if (e.two) |t| return t.experts','''}

pub fn applyMoe(e: *const Engine, ch: *Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const n = ch.n;
    const d = c.hidden;
    if (e.two) |t| return t.experts''')])
edit('model.zig',[('    /// The prompt\'s logits (its last row', (r/'group.zig').read_text()+'    /// The prompt\'s logits (its last row')])
edit('lanes.zig',[('done = 9 };','done = 9, fill_group = 10 };'),('    first: u64 = 0,','    prefetched: bool = false,\n    first: u64 = 0,'),('    wire: Wire = .{},','    wire: Wire = .{},\n    staging: bool = false,'),('    fn prefillFnImpl(', (r/'lanes-group.zig').read_text()+'    fn prefillFnImpl('),('        const ids = s.prompt();\n        const len','''        if (self.streams.getPtr(s)) |lane| if (lane.prefetched) {
            lane.prefetched = false;
            return;
        };
        const ids = s.prompt();
        const len'''),('        const replay = len -| m.cfg.window;', '        if (self.staging) return;\n        const replay = len -| m.cfg.window;'),('            9 => .done,','            9 => .done,\n            10 => .fill_group,'),('            .fill_chunk => {','''            .fill_group => {
                const count = try r.int(u32);
                if (count < 2 or count > max_streams) return error.BadFrame;
                var inputs: [max_streams]Model.FillInput = undefined;
                for (inputs[0..count]) |*input| {
                    const id = try r.int(u32);
                    if (id >= max_streams) return error.BadSlot;
                    input.* = .{ .slot = id, .base = @intCast(try r.int(u64)), .seq = seqs[id].items };
                }
                try m.fillGroup(inputs[0..count], null);
            },
            .fill_chunk => {''')])
edit('lanes_main.zig',[('        while (admitted < reqs.len and core.activeCount() < par) {','''        const first = admitted;
        var batch: [dsv41.model.max_streams]*lanes.Stream = undefined;
        while (admitted < reqs.len and core.activeCount() + admitted - first < par) {'''),('            admitted += 1;\n            core.addStream','''            batch[admitted - first] = &j.stream;
            admitted += 1;
        }
        try ln.prefillGroup(batch[0 .. admitted - first]);
        for (jobs[first..admitted]) |*j| {
            const r = j.req;
            core.addStream''')])
