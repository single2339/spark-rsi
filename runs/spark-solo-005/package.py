from source import *
from spark_rsi.evolve import write_json
r=Path(__file__).parent
expert='zig/src/families/dsv41/exl3_experts.zig'
rnd='zig/src/families/dsv41/round.zig'
cu='zig/kernels/cuda/experts_prefill.cu'
def cuda_source(arm):
    raw=(r/'vendor/experts_grouped.cuh').read_text()
    def part(a,b):
        i=raw.index(a);return raw[i:raw.index(b,i)]
    # Reuse the installed TensorFold checkout's codebook, independent MMA accumulators,
    # split reduction, and producer/consumer protocol. Only take device-side code.
    support=part('// Two codebook values','template <int K2>\n__device__ __forceinline__ void load_words')
    support+=part('__device__ __forceinline__ void cp_async16','__device__ __forceinline__ void ldmatrix_x4')
    support+=part('constexpr float EPI_HAD','template <int CB, int NT, int W, int S, int LO, int HI, int EPI>\n__global__')
    k=part('template <int CB, int NT, int W, int S, int LO, int HI, int EPI>\n__global__','struct GroupedArgs')
    k=k[k.index('__global__'):].replace('__global__ void __launch_bounds__(W * 32, 4) grouped_cp_kernel(', 'extern "C" __global__ void __launch_bounds__(128, 4) tf_solo_gate_up(')
    k=k.replace('int K, int N, int P, int SK, int maxm, int slots','int, int, int P, int, int maxm, int')
    start=k.index('    static_assert')
    stages={'THIN2':2,'THIN4STAGE':4}.get(arm,3)
    k=k[:start]+f'    constexpr int CB=2, NT=8, W=4, S={stages}, LO=2, HI=10, EPI=1;\n    constexpr int K=5120, N=1152, SK=4, slots=7;\n'+k[start:]
    k=k.replace('const int MT = (maxm + 15) / 16;', 'constexpr int MT = 1;').replace('const int NY = gridDim.y, NZ = gridDim.z;', 'constexpr int NY = N / 128, NZ = 2 * SK;')
    # Down is always the unmodified native kernel.
    i=k.index('        if constexpr (EPI == 2)');j=k.index('\n    }\n    if constexpr (EPI == 1)',i)
    k=k[:i]+k[j:]
    if arm!='SHAPE':
        k=k.replace('constexpr int RR = 8;', 'constexpr int RR = 4;')
        i=k.index('    for (int hp =');j=k.index('#pragma unroll',i)
        k=k[:i]+'    for (int hp = 0; hp < 1; ++hp) {\n'+k[j:]
        k=k.replace('red[warp][g][col] =','if (g < RR) red[warp][g][col] =').replace('red[warp][g][col + 1] =','if (g < RR) red[warp][g][col + 1] =')
        k=k.replace('const int r0 = rows_sh[g], r1 = rows_sh[g + 8];','const int r0 = rows_sh[g], r1 = -1;')
    return '\n// Gate/up decode specialization derived from TensorFold experts_grouped.cuh.\n// After ExLlamaV3, MIT, Copyright (c) 2025 Turboderp.\n#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1210\n#include <cuda_fp16.h>\nnamespace tf_solo_gate {\n'+support+'static_assert(sizeof(DecodeEpi) == 144);\n'+k+'}\n#endif\n'
def make(arm,proposal):
    orig,parent=sources()
    if cu not in orig: orig[cu]=parent[cu]=(up/cu).read_text()
    src=parent.copy()
    src[cu]+=cuda_source(arm)
    replace(src,expert,'    base: cuda.Module,','    solo_module: ?cuda.Module = null,\n    solo_gate: cuda.Function = undefined,\n    base: cuda.Module,')
    replace(src,expert,'        return k;', '''        if (codebook == 2 and cuda.kernels.experts_prefill.len != 0 and (d.capability(0) catch 0) == 121) {
            var module = cuda.Module.load(d, cuda.kernels.experts_prefill) catch return k;
            k.solo_gate = module.function("tf_solo_gate_up") catch {
                module.unload();
                return k;
            };
            k.solo_module = module;
        }
        return k;''')
    replace(src,expert,'        k.base.unload();','        if (k.solo_module) |*module| module.unload();\n        k.base.unload();')
    sig='pub fn decode(k: *const Kernels'
    i=src[expert].index(sig);j=src[expert].index('    var ls =',i)
    decl=src[expert][i:j]
    repl=decl+'''    return decodeTarget(k, s, ex, sc, x, x_stride, pick, wts, out, r, limit, false);
}

pub fn narrowGate(k: *const Kernels, ex: weights.Experts, slots: usize, r: usize) ?cuda.Function {
    if (k.solo_module == null or r == 0 or r > 4 or ex.dims != 5120 or ex.width != 1152 or slots != 7 or ex.count != 385 or ex.k2_gu[0] < 2 or ex.k2_gu[1] > 10) return null;
    const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
    if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic)) std.debug.print("rsi solo LABEL rows={d}\\n", .{r});
    return k.solo_gate;
}

'''.replace('LABEL',arm)+decl.replace('pub fn decode(','pub fn decodeTarget(').replace('limit: f32)','limit: f32, target: bool)')
    replace(src,expert,decl,repl)
    key='    for (&ls, fs) |*l, f| try cuda.launch.launch(f, l.cfg, s, &l.args);'
    replace(src,expert,key,'    if (target) fs[1] = narrowGate(k, ex, sc.slots, r) orelse fs[1];\n'+key)
    key='else try exl3_experts.decode(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);'
    replace(src,rnd,key,key.replace('.decode(','.decodeTarget(').replace('c.swiglu_limit);','c.swiglu_limit, e.world == 2);'))
    d=r/arm;d.mkdir()
    full=patch(orig,src);inc=patch(parent,src)
    (d/'candidate.patch').write_bytes(full);(d/'increment.patch').write_bytes(inc)
    write_json(d/'proposal.json',{**meta,'target':arm,'hypothesis':proposal['hypothesis'],'source_files':{k:sha(v.encode()) for k,v in orig.items()},'parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
    return d
