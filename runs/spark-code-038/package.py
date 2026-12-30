"""Compose the frozen two-cohort experiment with the measured 035 parent."""
import difflib
import hashlib
import json
from pathlib import Path

root = Path(__file__).parent
parent = Path('domains/spark/patches/grouped-greedy-prompt-head')
upstream = Path('runs/spark-code-001/upstream')
meta = json.loads((parent/'proposal.json').read_text())
assert json.loads((root.with_name('spark-code-037')/'final.json').read_text())['recommended'] == '035'
files = meta['source_files']
path = 'zig/src/families/dsv41/model.zig'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def patch(old, new):
    return ''.join(''.join(difflib.unified_diff(old[n].splitlines(True),new[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files).encode()

def edit(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old,new)

raw = {n:(upstream/n).read_text() for n in files}
base = {n:(root/'parent-source'/n).read_text() for n in files}
assert sha(patch(raw,base))==meta['patch_sha256']
for mode in ('serial','parallel'):
    source = base.copy()
    whole = source[path]
    a = whole.index('    pub fn fillGroup(')
    b = whole.index('\n    }',a)
    body = whole[a:b]
    anchor = '        for (0..c.layers) |li| {'
    body = edit(body,anchor,'''        // The expert copy, compute and unpack touch only xs, ws and the two routed groups.
        // All attention, router and NCCL work remains ordered on the original stream.
        const eligible = grouped_head and inputs.len == 4 and e.world == 2 and c.layers == 40;
        const concurrent = MODE;
        var side: ?cuda.Stream = if (eligible and concurrent) try cuda.Stream.init(e.d,true) else null;
        defer if (side) |*s| { s.synchronize() catch {}; s.deinit(); };
        var ready: ?cuda.Event = if (side != null) try cuda.Event.init(e.d,false) else null;
        defer if (ready) |*v| v.deinit();
        var done: ?cuda.Event = if (side != null) try cuda.Event.init(e.d,false) else null;
        defer if (done) |*v| v.deinit();
        const CohortProbe = struct { var sampled = std.atomic.Value(bool).init(false); };
        const sample = eligible and !CohortProbe.sampled.load(.monotonic);
        var marks: [161]cuda.Event = undefined;
        var made: usize = 0;
        defer for (marks[0..made]) |*v| v.deinit();
        if (sample) {
            for (&marks) |*ev| { ev.* = try cuda.Event.init(e.d,true); made += 1; }
            try marks[160].record(e.s);
        }
        var active: [40]bool = @splat(false);
        var split_layers: usize = 0;
        const ws: exl3_experts.RoutedRows = .{ .x=m.ch.x, .pick=m.ch.pick, .wts=m.ch.wts, .out=m.ch.pm, .rows=m.ch.cap };
        for (0..c.layers) |li| {
            var split = eligible;
            if (eligible) {
                var count = [2]usize{0,0};
                for (inputs,0..) |input, j| count[j / 2] += if (li < c.layers/2) input.seq.len else @min(c.window,input.seq.len);
                split = count[0] >= exl3_experts.exact_rows and count[1] >= exl3_experts.exact_rows;
            }
            if (split) { active[li]=true; split_layers+=1; }'''.replace('MODE','true' if mode=='parallel' else 'false'))
    anchor = '                rows += ch.n;'
    body = edit(body,anchor,anchor+'''
                if (split and j == 1) {
                    const expert_stream = side orelse e.s;
                    if (side) |s| { try ready.?.record(e.s); try s.wait(ready.?); }
                    if (sample) try marks[4*li].record(expert_stream);
                    try exl3_experts.promptBatch(e.ex,expert_stream,e.w.layers[li].experts,m.ch.xs,ws,routed[0..2],c.swiglu_limit);
                    if (sample) try marks[4*li+1].record(expert_stream);
                    if (side != null) try done.?.record(expert_stream);
                    if (sample) try marks[4*li+2].record(e.s);
                }''')
    old='''            if (rows >= exl3_experts.exact_rows) {
                const ws: exl3_experts.RoutedRows = .{ .x = m.ch.x, .pick = m.ch.pick, .wts = m.ch.wts, .out = m.ch.pm, .rows = m.ch.cap };'''
    body=edit(body,old,'''            if (split) {
                if (sample) try marks[4*li+3].record(e.s);
                if (side != null) try e.s.wait(done.?);
                try exl3_experts.promptBatch(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,routed[2..4],c.swiglu_limit);
            } else if (rows >= exl3_experts.exact_rows) {''')
    anchor='        std.debug.print("{{\\"group_prefill'
    ins=r'''        if (sample and split_layers > 0 and !CohortProbe.sampled.swap(true,.monotonic)) {
            var overlap: f32 = 0;
            var expert: f32 = 0;
            var other: f32 = 0;
            for (active,0..) |used, li| {
                if (!used) continue;
                var ms: [4]f32 = undefined;
                for (&ms,0..) |*v,k| v.*=try cuda.Event.elapsedMs(marks[160],marks[li*4+k]);
                overlap+=@max(0,@min(ms[1],ms[3])-@max(ms[0],ms[2]));
                expert+=ms[1]-ms[0]; other+=ms[3]-ms[2];
            }
            std.debug.print("{{\"rsi_cohorts\":\"MODE\",\"layers\":{d},\"expert_a_ms\":{d:.4},\"trunk_b_ms\":{d:.4},\"overlap_ms\":{d:.4}}}\n", .{split_layers,expert,other,overlap});
        }
'''.replace('MODE',mode)
    body=edit(body,anchor,ins+anchor)
    source[path]=whole[:a]+body+whole[b:]
    out=root/mode;out.mkdir(exist_ok=True)
    full, inc=patch(raw,source),patch(base,source)
    (out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(inc)
    manifest={**meta,'target':'cohort-'+mode,'hypothesis':'FIFO cohort split with '+mode+' expert dispatch', 'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(full),'child_sha256':sha(inc)}
    (out/'proposal.json').write_text(json.dumps(manifest,indent=2)+'\n')
