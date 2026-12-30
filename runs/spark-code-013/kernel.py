"""Adapt TensorFold's MMA2 trellis loader to short experts, in the deployed reduction order."""
from pathlib import Path
import json
r=Path(__file__).parent
s=(r/'upstream.cuh').read_text()
stages=json.loads((r/'proposal.json').read_text())['stages']
def part(a,b):return s[s.index(a):s.index(b,s.index(a))]
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
basic=part('// Two codebook values','__device__ __forceinline__ uint32_t load_pair')
copy=part('__device__ __forceinline__ void cp_async16','template <int CB, int K2, bool FOLD, int KB>\n__device__')
decode=part('template <int CB, int K2, int NW = 2>','template <int CB, int K2, int S, int KB>')
body=part('template <int CB, int K2, int S, int KB>\n__device__ __forceinline__ void m2_slice','template <int CB, int LO, int HI>\n__global__ void __launch_bounds__(256, 1) grouped_mma2_kernel')
body=body.replace('int S, int KB>','int S, int KB, int G>').replace('M2_ROWS','(16 * G)').replace('M2_TILES','8').replace('c += 256','c += 128').replace('float (&acc)[4][4][4]', 'float (&total)[G][4][4]').replace('i < 4','i < G')
body=replace(body,'    auto load =', '''    float acc[G][4][4] = {};
    float split[G][4][4] = {};
    auto load =''')
body=replace(body,'    }\n    cp_async_wait<0>();','''        // Each original chain has 20 K tiles. Fold four chains, then four splits.
        if ((st+1) % 5 == 0) {
            const int chain = (st / 5) % 4;
#pragma unroll
            for (int i=0; i<G; ++i)
#pragma unroll
                for (int q=0; q<4; ++q)
#pragma unroll
                    for (int c=0; c<4; ++c) {
                        split[i][q][c] = chain == 0 ? acc[i][q][c] : split[i][q][c] + acc[i][q][c];
                        acc[i][q][c] = 0.f;
                        if (chain == 3) total[i][q][c] += split[i][q][c];
                    }
        }
    }
    cp_async_wait<0>();''')
params='''const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work'''
entry=part('    const int u = blockIdx.z % nexp;', '// Prompt chunks\' gate/up with the input rotation inside')
entry=entry.replace('const int u = blockIdx.z % nexp;', 'const int pair = blockIdx.z % nexp;\n    const int u = work[pair*2];').replace('const int mb = blockIdx.x;', 'const int mb = work[pair*2+1] * (4/G) + blockIdx.x;')
entry=entry.replace('M2_ROWS','(16 * G)').replace('M2_TILES','8').replace('m2_rows_bytes<4, 4>()','S * (16 * G) * 72 * sizeof(half)').replace('float acc[4][4][4]', 'float acc[G][4][4]').replace('i < 4','i < G').replace('m2_slice<CB, K2_, 4, 4>','m2_slice<2, K2_, S, 4, G>').replace('if constexpr (K2_ >= LO && K2_ <= HI)','if constexpr (true)')
args='X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work'
out='// Derived from TensorFold experts_grouped.cuh and ExLlamaV3 (MIT).\n#include <cuda_fp16.h>\n#include <cstdint>\n'+basic+copy+decode+body
out+='template<int G, int S> __device__ __forceinline__ void gate('+params+') {\n'+entry
for g in (1,2):
    out+=f'extern "C" __global__ __launch_bounds__(128) void gate{g*16}('+params+') {gate<'+str(g)+','+str(stages)+'>('+args+');}\n'
(r/'gate.cu').write_text(out)
