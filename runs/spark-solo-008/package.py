from source import *
from spark_rsi.evolve import write_json
r=Path(__file__).parent
E='zig/src/families/dsv41/exl3_experts.zig'
C='zig/kernels/cuda/experts_prefill.cu'
L='zig/src/families/dsv41/lanes_main.zig'
options={'SHUFFLE':'Rank each distinct expert using register shuffles over the leaders of the valid expert groups.', 'BITRANK':'Use nine warp ballots over the bits of expert IDs to compute the sorted ranks of distinct experts.'}
fixed='Specialize gate/up rotation indexing to K=5120, S=7 and E=385 while retaining the fastest token-correct grouping from development.'
def device(arm):
    s=(r/'prep-reference.cuh').read_text()
    a=s.index('        extern __shared__'); b=s.index('        if (wts',a)
    s=s[:a]+(r/'group.cuh').read_text()+s[b:]
    a=s.index('            int routed =');b=s.index('            for (int d',a)
    s=s[:a]+'            if ((routed_mask >> (r * slots)) & ((1u << slots) - 1)) continue;\n'+s[b:]
    s=s.replace('template <typename TIN>\n__global__ void __launch_bounds__(PREP_THREADS) decode_prep_kernel(', 'using TIN = __nv_bfloat16;\nextern "C" __global__ void __launch_bounds__(PREP_THREADS) tf_small_prep_kernel(')
    if arm.startswith('FIXED'):
        s=s.replace('int K, int slots, int E, int R,','int, int, int, int R,')
        s=s.replace('    const int n = R * slots;', '    constexpr int K=5120, slots=7, E=385;\n    const int n = R * slots;')
    return '#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1210\n#define TF_BIT_RANK '+str(int(arm.endswith('BITRANK')))+'\n'+s+'\n#undef TF_BIT_RANK\n#endif\n'
def make(arm,why):
    orig,src=sources(); parent=src.copy()
    # Instrument the offline profiler; HTTP binaries do not execute this CLI.
    anchor='        const s0 = m.now();'
    replace(src,L,anchor,'''        const trace_single = ln.prof != null and par == 1 and admitted == finished + 1;
        const before = if (trace_single) jobs[finished].stream.emitted().len else 0;
'''+anchor)
    anchor='        step_ns += m.now() - s0;'
    replace(src,L,anchor,anchor+r'''
        if (trace_single) {
            const j = &jobs[finished];
            try w.print("{{\"rank\":0,\"verify_request\":{d},\"round\":{d},\"forward_ns\":{d},\"committed\":{d},\"before\":{d}}}\n", .{j.index, j.stream.rounds, m.t_forward, j.stream.emitted().len - before, before});
        }''')
    if arm!='TRACE':
        src[C]+='\n'+device(arm)
        replace(src,E,'    solo_gate: cuda.Function = undefined,','    solo_gate: cuda.Function = undefined,\n    small_prep: ?cuda.Function = null,')
        replace(src,E,'            k.solo_module = module;', '            k.small_prep = module.function("tf_small_prep_kernel") catch null;\n            k.solo_module = module;')
        anchor='    if (target) fs[1] = narrowGate(k, ex, sc.slots, r) orelse fs[1];'
        replace(src,E,anchor,'''    if (target) {
        if (narrowGate(k, ex, sc.slots, r)) |gate| {
            fs[1] = gate;
            if (k.small_prep) |prep| {
                fs[0] = prep;
                const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
                if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic)) std.debug.print("rsi solo '''+arm+''' rows={d}\\n", .{r});
            }
        }
    }''')
    d=r/arm;d.mkdir();inc=patch(parent,src);full=patch(orig,src)
    (d/'increment.patch').write_bytes(inc);(d/'candidate.patch').write_bytes(full)
    write_json(d/'proposal.json',{**meta,'target':arm,'hypothesis':why,'parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
    return d
