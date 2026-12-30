"""Bind cuda-exl3's M-tiled pipeline to the native work lists and raw FP32 accumulator."""
from pathlib import Path
r=Path(__file__).parent
root=r/'cuda-exl3/src/cuda_exl3/csrc'
up=(root/'gemm.cu').read_text()
def between(a,b):return up[up.index(a):up.index(b,up.index(a))]
out='/*\n'+(r/'cuda-exl3/LICENSE').read_text()+'*/\n'
for name in ['exl3_common','exl3_codebook','exl3_dq']:
    out+='\n'.join(l for l in (root/(name+'.cuh')).read_text().splitlines() if l!='#pragma once' and not l.startswith('#include "'))+'\n'
out+='namespace cuda_exl3 {\n'+between('template <bool H_ACC>','template <>\nstruct Acc<true>')+between('template <int BITS, int CB, int BM, int BN, int BK, int NWARPS, int STAGES, int WARP_N_>', '// SPLIT: this block')
signature="""const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int k, int n, int p, int sk, int wk, int maxm, int slots, int nexp, const int* work"""
out+='template<int BITS,int BM> __device__ __forceinline__ void routed('+signature+''', int u, int expert, int tile, int mat) {
    constexpr int CB=2, BN=128, BK=64, NWARPS=4, STAGES=2, WARP_N_=32;
    using Cfg=GemmCfg<BITS,CB,BM,BN,BK,NWARPS,STAGES,WARP_N_>;
    extern __shared__ __align__(16) int4 smem[];
    __shared__ int row_map[BM];
    const int t=threadIdx.x, lane=t&31, warp=t>>5, warp_m=warp/Cfg::WARPS_N, warp_n=warp%Cfg::WARPS_N;
    const int first=tile*32+(int)blockIdx.x*BM;
    if (t<BM) {
        int code=first+t<maxm ? members[u*maxm+first+t] : -1;
        row_map[t]=code<0 ? -1 : (code>>5)*slots+(code&31);
    }
    __syncthreads();
    if (row_map[0]<0) return;
    const half* A=mat?X1:X0;
    const uint16_t* Bq=reinterpret_cast<const uint16_t*>(mat?TP1[expert]:TP0[expert]);
    const int n_tiles_full=n/16,n_off=0,n0=blockIdx.y*BN,kt_begin=0,kt_end=k/BK;
'''
body=between('    // ---- global -> shared staging','    // ---- epilogue ---')
body=body.replace('int grow = m0 + row;', 'int grow = row_map[row];').replace('const bool real = real_row[(i - t) / Cfg::NTHREADS];','const bool real = grow >= 0;').replace('(size_t) grow * (k / 8)','(size_t) (real ? grow : 0) * (k / 8)').replace('Acc<H_ACC>','Acc<false>')
body=body.replace('    for (int kt = kt_begin;', '    for (int kt = kt_begin;')
body=body.replace('    typename A_::T frag_c[Cfg::MBLK][Cfg::NBLK];','    typename A_::T frag_c[Cfg::MBLK][Cfg::NBLK], partial[Cfg::MBLK][Cfg::NBLK]{}, total[Cfg::MBLK][Cfg::NBLK]{};')
pos=body.rindex('\n    }')
body=body[:pos]+'''
        // TensorFold folds four consecutive 20-ktile chains per split.
        if ((kt+1)%5==0) {
            int chain=(kt/5)%4;
            #pragma unroll
            for(int m=0;m<Cfg::MBLK;++m)
                #pragma unroll
                for(int n=0;n<Cfg::NBLK;++n)
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        partial[m][n][j]=chain==0 ? frag_c[m][n][j] : partial[m][n][j]+frag_c[m][n][j];
                        frag_c[m][n][j]=0.0f;
                        if(chain==3) total[m][n][j]+=partial[m][n][j];
                    }
        }'''+body[pos:]
out+=body+'''
    cp_async_wait<0>();
    #pragma unroll
    for(int m=0;m<Cfg::MBLK;++m) {
        const int base=warp_m*Cfg::WARP_M+m*16+(lane>>2);
        #pragma unroll
        for(int b=0;b<Cfg::NBLK;++b) {
            const int c=n0+warp_n*Cfg::WARP_N+b*8+2*(lane&3);
            #pragma unroll
            for(int h=0;h<2;++h) {
                const int dest=row_map[base+h*8];
                if(dest>=0) *reinterpret_cast<float2*>(Z+((size_t)mat*p+dest)*n+c)=make_float2(total[m][b][2*h], total[m][b][2*h+1]);
            }
        }
    }
}
'''
for bm in (16,32):
    out+=f'extern "C" __global__ __launch_bounds__(128) void routed{bm}('+signature+''') {
    const int mat=blockIdx.z/nexp;
    const int pair=blockIdx.z%nexp,u=work[2*pair];
    if(u<0 || u>=*ucount) return;
    const int expert=uids[u]; if(expert==384) return;
    const int width=(mat?K2_1:K2_0)[expert];
    const int tile=work[2*pair+1];
'''+f'''    #define RUN(B) routed<B,{bm}>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,k,n,p,sk,wk,maxm,slots,nexp,work,u,expert,tile,mat)
    if(width==4) RUN(2); else if(width==6) RUN(3); else __trap();
    #undef RUN
}}
'''
out+='''extern "C" __global__ void sharedList(const int2* src,int2* dst,const int* ids,const int* count,int n,int shared_n) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n) {
        int2 v=src[j];
        if(v.x>=0 && v.x<*count && ids[v.x]==384 && v.y>=0 && v.y<shared_n) dst[v.y]=v;
    }
}
}
'''
(r/'gate.cu').write_text(out)
