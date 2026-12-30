from source import base,meta,patch,replace,sha,sources,up
from spark_rsi.evolve import write_json
from pathlib import Path
r=Path(__file__).parent
def make(arm,spec,why):
    orig,parent=sources()
    win='zig/src/core/lanes/windows.zig'
    if 'floor' in spec and win not in orig:orig[win]=parent[win]=(up/win).read_text()
    src=parent.copy()
    notice='const Notice = struct { var seen = std.atomic.Value(bool).init(false); };\n            if (!Notice.seen.swap(true,.monotonic)) std.debug.print("rsi solo '+arm+'\\n", .{});'
    if 'floor' in spec:
        k='    for (plans, probs, counts) |*p, chances, c| {'
        replace(src,win,k,'''    if (e.alone and plans.len == 1 and e.cfg.solo_draft_cap == 3 and plans[0].kind == .head and plans[0].parents == null and plans[0].lanes == null) {
        const next = counts[0];
        if (next < plans[0].held and next + 2 <= e.cfg.batch_rows and probs[0][next] >= '''+str(spec['floor'])+''') {
            '''+notice+'''
            counts[0] = next + 1;
        }
    }
'''+k)
    if 'alpha' in spec:
        f='zig/src/families/dsv41/exl3_experts.zig';dr='zig/src/families/dsv41/draft.zig';cu='zig/kernels/cuda/experts_prefill.cu'
        src[cu]+='''
extern "C" __global__ void tf_draft_logit_scale(float* logits, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) logits[col] *= '''+f"{1/spec['alpha']:.9f}"+'''f;
}
'''
        replace(src,f,'    solo_gate: cuda.Function = undefined,','    solo_gate: cuda.Function = undefined,\n    draft_scale: cuda.Function = undefined,')
        replace(src,f,'            k.solo_module = module;','            k.draft_scale = module.function("tf_draft_logit_scale") catch {\n                module.unload();\n                return k;\n            };\n            k.solo_module = module;')
        k='        try dr.mk.steps(t, dr.local, dr.out, ts, N, n, steps, dr.msc, .{ .ctx = &g, .run = MarkovGather.run });'
        rows='1' if spec['positions']=='first' else 'steps'
        replace(src,dr,k,'''        if (N == 1 and n == 3 and e.world == 2 and e.two == null and dr.graphs == null and e.ex.solo_module != null) {
            '''+notice+'''
            const cols = dr.mk.n_cols * '''+rows+''';
            var args: cuda.Args = .{};
            args.add(dr.local);
            args.add(@as(c_int, @intCast(cols)));
            try cuda.launch.launch(e.ex.draft_scale, .{ .grid = .{ .x = @intCast((cols+255)/256) }, .block = .{ .x = 256 } }, e.s, &args);
        }
'''+k)
    d=r/arm;d.mkdir()
    inc=patch(parent,src);full=patch(orig,src)
    (d/'increment.patch').write_bytes(inc);(d/'candidate.patch').write_bytes(full)
    write_json(d/'proposal.json',{**meta,'target':arm,'hypothesis':why,'mutation':spec,'source_files':{k:sha(v.encode()) for k,v in orig.items()},'parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
    return d
