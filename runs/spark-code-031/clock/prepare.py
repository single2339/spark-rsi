import difflib,json
from pathlib import Path
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream');base=Path('runs/spark-code-024/parent-src')
meta=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())
src={k:(base/k).read_text() for k in meta['source_files']}
f='zig/src/families/dsv41/lanes_main.zig';s=src[f]
def edit(a,b):
    global s
    assert s.count(a)==1
    s=s.replace(a,b)
edit('    const par = parallel', '    profile = false;\n    phases = false;\n    const par = parallel')
edit('    while (finished < reqs.len) {','    var batch_start:u64=0;\n    const arms=[_]i64{2,3,2,3,3,2,3,2,2,3};\n    while (finished < reqs.len) {')
edit('        while (admitted < reqs.len and core.activeCount() + admitted - first < par) {','''        const idle = admitted == finished;
        if (idle) {
            core.deinit();
            cfg.k.draft_slack=arms[admitted/4];
            core=lanes.Engine.init(gpa,&cfg,ln.backend(),clock.clock());
            batch_start=m.now();
        }
        while (idle and admitted < reqs.len and admitted-first < 4 and core.activeCount() + admitted-first < par) {''')
edit('        step_ns += m.now() - s0;', '        const step_end=m.now();\n        step_ns += step_end - s0;')
edit('            j.stream.deinit(gpa);',r'''            if (finished==admitted and finished%4==0) std.debug.print("{{\"group\":{d},\"slack\":{d},\"rounds\":{d},\"engine_ns\":{d}}}\n", .{finished/4,core.rule.k.draft_slack,core.steps,step_end-batch_start});
            j.stream.deinit(gpa);''')
src[f]=s
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),v.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,v in src.items()))
