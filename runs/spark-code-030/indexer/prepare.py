"""Measure current parent selection versus the existing device visibility kernel, without replacing the selection."""
from pathlib import Path
import difflib,json
from spark_rsi.evolve import write_json
r=Path(__file__).parent;base=Path('runs/spark-code-024/parent-src');up=Path('runs/spark-code-001/upstream')
meta=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())
src={n:(base/n).read_text() for n in meta['source_files']}
f='zig/src/families/dsv41/prompt.zig'
at='    if (n_comp_end > ch.max_comp) return error.ChunkTooLong;'
assert src[f].count(at)==1
src[f]=src[f].replace(at,at+'''
    // Instrumented small-context workload. Each event is on the original compute stream.
    if (n_comp_end > 512 or n_comp_end > c.index_topk) return error.ProbeOutOfRange;
    var t0 = try cuda.Event.init(e.d, true); defer t0.deinit();
    var t1 = try cuda.Event.init(e.d, true); defer t1.deinit();
    var t2 = try cuda.Event.init(e.d, true); defer t2.deinit();
    try t0.record(e.s);''')
at='    sh.kk = kk;'
assert src[f].count(at)==1
src[f]=src[f].replace(at,at+r'''
    try t1.record(e.s);
    try e.ops.iotaVis(e.s,ch.vis,ch.cidxp,n_comp_end,n);
    try t2.record(e.s); try t2.synchronize();
    const count=n*n_comp_end;
    const a=std.heap.page_allocator;
    const native=try a.alloc(i64,count); defer a.free(native);
    const direct=try a.alloc(i64,count); defer a.free(direct);
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(native.ptr,ch.cidx,count*8),"native selected columns");
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(direct.ptr,ch.cidxp,count*8),"direct visible columns");
    var wrong:usize=0;
    for(native,direct) |x,y| if (x!=y) {wrong+=1;};
    std.debug.print("{{\"index_probe\":{d},\"keyed\":{},\"source\":{},\"pool\":{},\"rows\":{d},\"columns\":{d},\"wrong\":{d},\"native_ms\":{d:.6},\"direct_ms\":{d:.6}}}\n",.{li,keyed,li==c.candidate_source,pooled,n,n_comp_end,wrong,try cuda.Event.elapsedMs(t0,t1),try cuda.Event.elapsedMs(t1,t2)});''')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in src))
write_json(r/'protocol.json',dict(parent='023',cases=['train','transfer'],scope='Instrumented prefill only. Compare native selection and device visibility range for every layer/request index call with width <=512; retain native CIDX for attention. Exclude padding stage from the comparison. Track role, actual count, branch, and CUDA stream time. No candidate or promotion from this probe.'))
