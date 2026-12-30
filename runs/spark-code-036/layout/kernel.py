"""Keep the released native MMA arithmetic; change only the packed weight addressing."""
from pathlib import Path
r=Path(__file__).parent
s=Path('runs/spark-code-013/upstream.cuh').read_text()
def part(a,b):
    return s[s.index(a):s.index(b,s.index(a))]
base=part('// Two codebook values','template <int CB, int K2, int NT, int PF>')+part('constexpr int MMA_ROWS','// Prompt chunks with each warp decoding')
base=base.replace('template <int CB, int K2, bool FOLD, int KB>', 'template <int CB, int K2, bool FOLD, int KB, bool BLOCKED>')
base=base.replace('const size_t kstride = (size_t)NTILES * Fmt<K2>::TW;', 'const size_t kstride = (BLOCKED ? 4u : (size_t)NTILES) * Fmt<K2>::TW;')
a='((size_t)dk * NTILES + nt0 + dn)'
assert base.count(a)==1
base=base.replace(a,'(BLOCKED ? (size_t)nt0 * KT + dk * 4 + dn : (size_t)dk * NTILES + nt0 + dn)')
base=base.replace('template <int CB, int LO, int HI, bool FOLD, int KB>\n__global__ void __launch_bounds__(256) grouped_mma_kernel', 'template <int CB, int LO, int HI, bool FOLD, int KB, bool BLOCKED>\n__device__ __forceinline__ void nativeMma').replace('mma_slice<CB, K2_, FOLD, KB>', 'mma_slice<CB, K2_, FOLD, KB, BLOCKED>')
signature=part('grouped_mma_kernel(',') {').split('(',1)[1]
args='X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work'
out='// Derived from the MIT-licensed TensorFold experts_grouped.cuh.\n#include <cuda_fp16.h>\n#include <stdint.h>\n'+base
for name,v in [('stock','false'),('blocked','true')]:
    out+=f'extern "C" __global__ __launch_bounds__(256) void layout_{name}({signature}) {{ nativeMma<2,2,16,true,4,{v}>({args}); }}\n'
out+='''
extern "C" __global__ void layout_pack(const uint32_t* base, uint32_t* dest, const uint64_t* gate, const uint64_t* up,
    const int* gate_k2, const int* up_k2, uint64_t* ptrs, int experts, int kt, int nt) {
    int expert=blockIdx.y, mat=blockIdx.z, tw=4*(mat ? up_k2[expert] : gate_k2[expert]);
    auto src=reinterpret_cast<const uint32_t*>(mat ? up[expert] : gate[expert]);
    uint32_t* dst=dest+(src-base);
    if (blockIdx.x==0 && threadIdx.x==0) ptrs[mat*experts+expert]=reinterpret_cast<uint64_t>(dst);
    for (int off=blockIdx.x*blockDim.x+threadIdx.x; off<kt*nt*tw; off+=gridDim.x*blockDim.x) {
        int tile=off/tw, k=tile/nt, n=tile%nt;
        dst[(((n/4)*kt+k)*4+n%4)*tw+off%tw]=src[off];
    }
}
'''
(r/'gate.cu').write_text(out)
