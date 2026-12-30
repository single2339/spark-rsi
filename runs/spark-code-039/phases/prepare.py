"""Insert named one-thread markers into the unchanged incumbent's three real paths."""
import difflib,json
from pathlib import Path

r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
base=r.parent.with_name('spark-code-038')/'parent-source'
pfx='zig/src/families/dsv41/'
m=pfx+'model.zig'; lane=pfx+'lanes_main.zig'
names=sorted(set(json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())['source_files'])|{lane})
s={n:((base/n) if (base/n).exists() else up/n).read_text() for n in names}
ops=['batch_begin','batch_end','prefill_begin','prefill_end','verify_begin','verify_end','draft_begin','draft_end']
(r/'gate.cu').write_text(''.join('extern "C" __global__ void rsi_'+n+'() {}\n' for n in ops))
def replace(k,a,b):
    assert s[k].count(a)==1,a
    s[k]=s[k].replace(a,b)
replace(m,'    graph_seq: u64 = 0,', '''    phase_module: cuda.Module,
    phase_fun: [8]cuda.Function,
    graph_seq: u64 = 0,''')
header=next(l for l in s[m].splitlines() if l.startswith('    pub fn open('))
replace(m,header,'''    pub fn phaseMark(m: *Model, id: usize) !void {
        var args: cuda.Args = .{};
        try cuda.launch.launch(m.phase_fun[id],.{.grid=.{.x=1,.y=1,.z=1},.block=.{.x=1,.y=1,.z=1}},m.stream,&args);
    }
'''+header)
replace(m,'        errdefer m.stream.deinit();','''        errdefer m.stream.deinit();
        const Image = struct { const aligned align(8) = @embedFile("read.cubin").*; };
        m.phase_module = try cuda.Module.load(d,&Image.aligned);
        errdefer m.phase_module.unload();
'''+''.join('        m.phase_fun[%d] = try m.phase_module.function("rsi_%s");\n'%(i,n) for i,n in enumerate(ops)))
replace(m,'    pub fn close(m: *Model) void {\n        m.joinAhead();\n        m.stream.synchronize() catch {};','    pub fn close(m: *Model) void {\n        m.joinAhead();\n        m.stream.synchronize() catch {};\n        m.phase_module.unload();')
for name,i in [('fillGroup',2),('fillChunk',2),('verify',4),('pass',6)]:
    a=next(l for l in s[m].splitlines() if l.startswith('    pub fn '+name+'('))
    replace(m,a,a+f'\n        try m.phaseMark({i});\n        defer m.phaseMark({i+1}) catch {{}};')
# Admit a new four-request batch only after the previous four have finished. Inside each batch retain normal lane behavior.
replace(lane, '    const started = std.Io.Timestamp.now(io, .awake);', '    const started = std.Io.Timestamp.now(io, .awake);\n    var batch_start = started;')
replace(lane,'        while (admitted < reqs.len and core.activeCount() + admitted - first < par) {','''        if (admitted == finished and admitted % 4 == 0) {
            batch_start = std.Io.Timestamp.now(io, .awake);
            try m.phaseMark(0);
        }
        while (admitted < reqs.len and admitted < (finished / 4 + 1)*4 and core.activeCount() + admitted - first < par) {''')
a='            j.proposer.deinit();\n        }\n    }\n    const total_s'
replace(lane,a,r'''            j.proposer.deinit();
        }
        if (admitted == finished and admitted % 4 == 0) {
            try m.phaseMark(1);
            try w.print("{{\"rsi_batch_finished\":{d},\"elapsed_ms\":{d:.4}}}\n", .{finished / 4, seconds(batch_start, io) * 1000});
            try w.flush();
        }
    }
    const total_s''')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),s[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
