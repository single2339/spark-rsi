// Derived from TensorFold experts_grouped.cuh and ExLlamaV3 (MIT).
#include <cuda_fp16.h>
#include <cstdint>
// Two codebook values (CB 0 3inst, 1 mcg, 2 mul1) as a half2, bit-identical to ExLlamaV3's decode_3inst_2<cb>.
template <int CB>
__device__ __forceinline__ uint32_t cb_pair(uint32_t s0, uint32_t s1) {
    if constexpr (CB == 2) {
        const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
        const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
        const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
        const uint32_t hv = __byte_perm(sum0, sum1, 0x5410);
        half2 h = *reinterpret_cast<const half2*>(&hv);
        half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
        return *reinterpret_cast<uint32_t*>(&r);
    } else {
        uint32_t x0, x1;
        if constexpr (CB == 1) {
            x0 = s0 * 0xCBAC1FEDu;
            x1 = s1 * 0xCBAC1FEDu;
        } else {
            x0 = s0 * 89226354u + 64248484u;
            x1 = s1 * 89226354u + 64248484u;
        }
        x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        uint32_t lo = __byte_perm(x0, x1, 0x5410);
        uint32_t hi = __byte_perm(x0, x1, 0x7632);
        half2 r = __hadd2(*reinterpret_cast<half2*>(&lo), *reinterpret_cast<half2*>(&hi));
        return *reinterpret_cast<uint32_t*>(&r);
    }
}

// K2 half-bits a value: a tile is 4 * K2 words; a lane's eight windows fall in NG runs of GV within two words.
template <int K2>
struct Fmt {
    static constexpr int TW = 4 * K2;
    static constexpr int LW = (TW + 31) / 32;
    // windows sharing one 64-bit merge (tests/cuda/test_exl3_experts.py checks every K2)
    static constexpr int GV = (K2 >= 13) ? 2 : ((K2 == 7 || (K2 >= 9 && K2 <= 12) || K2 == 16) ? 4 : 8);
    static constexpr int NG = 8 / GV;
    __host__ __device__ static constexpr int end(int p) { return (p >> 1) * K2 + ((p & 1) ? K2 : (K2 >> 1)); }
    // right shift of window j of a run (run starts at an even position) relative to the run's last window
    __host__ __device__ static constexpr int off(int j) { return end(GV - 1) - end(j); }
};

template <int K2>
struct LaneMap {
    int hi[Fmt<K2>::NG], lo[Fmt<K2>::NG], sh[Fmt<K2>::NG];
    __device__ __forceinline__ explicit LaneMap(int lane) {
        constexpr int TW = Fmt<K2>::TW, GV = Fmt<K2>::GV;
#pragma unroll
        for (int g = 0; g < Fmt<K2>::NG; ++g) {
            const int last_end = Fmt<K2>::end(8 * lane + g * GV + GV - 1) + 128 * K2;
            const int hr = (last_end - 1) >> 5;
            hi[g] = hr % TW;
            lo[g] = (hr + TW - 1) % TW;
            sh[g] = (hr + 1) * 32 - last_end;
        }
    }
};

template <int LW>
__device__ __forceinline__ uint32_t fetch(const uint32_t (&w)[LW], int idx) {
    if constexpr (LW == 1) {
        return __shfl_sync(0xffffffffu, w[0], idx);
    } else {
        const uint32_t a = __shfl_sync(0xffffffffu, w[0], idx & 31);
        const uint32_t b = __shfl_sync(0xffffffffu, w[1], idx & 31);
        return idx < 32 ? a : b;
    }
}

// This lane's eight values of a tile as the B fragments of its two n8 halves.
template <int CB, int K2>
__device__ __forceinline__ void decode_tile(const uint32_t (&w)[Fmt<K2>::LW], const LaneMap<K2>& m, int lane,
                                            uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t st[8];
    if constexpr (K2 == 8) {
        // 4 bits: lane L's windows are exactly words L-1 and L (the GLM kernel's decode)
        const uint32_t p = __shfl_sync(0xffffffffu, w[0], (lane + 31) & 31);
        const uint32_t s = __funnelshift_r(w[0], p, 20);
        st[0] = (s >> 8) & 0xffffu;
        st[1] = (s >> 4) & 0xffffu;
        st[2] = s & 0xffffu;
        st[3] = w[0] >> 16;
        st[4] = (w[0] >> 12) & 0xffffu;
        st[5] = (w[0] >> 8) & 0xffffu;
        st[6] = (w[0] >> 4) & 0xffffu;
        st[7] = w[0] & 0xffffu;
    } else {
        constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const uint32_t whi = fetch<Fmt<K2>::LW>(w, m.hi[g]);
            const uint32_t wlo = fetch<Fmt<K2>::LW>(w, m.lo[g]);
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    b0[0] = cb_pair<CB>(st[0], st[1]);
    b0[1] = cb_pair<CB>(st[2], st[3]);
    b1[0] = cb_pair<CB>(st[4], st[5]);
    b1[1] = cb_pair<CB>(st[6], st[7]);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&a)[4], const void* smem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(s));
}

template <int CB, int K2, int NW = 2>
__device__ __forceinline__ void m2_decode(const uint32_t* ts, int TW, const LaneMap<K2>& map, int lane,
                                          uint32_t (&b)[NW][4]) {
    constexpr int LW = Fmt<K2>::LW;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        uint32_t w[LW];
#pragma unroll
        for (int l = 0; l < LW; ++l) w[l] = (l * 32 + lane < Fmt<K2>::TW) ? ts[j * TW + l * 32 + lane] : 0u;
        uint32_t b0[2], b1[2];
        decode_tile<CB, K2>(w, map, lane, b0, b1);
        b[j][0] = b0[0]; b[j][1] = b0[1]; b[j][2] = b1[0]; b[j][3] = b1[1];
    }
}

template <int CB, int K2, int S, int KB, int G>
__device__ __forceinline__ void m2_slice(const uint32_t* __restrict__ T, int NTILES, int KT, int nt0,
                                         const half* __restrict__ X, int K, const int* rows_sh, int live, int warp,
                                         int lane, half* As, uint32_t* Ts, float (&total)[G][4][4]) {
    constexpr int TW = Fmt<K2>::TW;
    constexpr int LD = KB * 16 + 8;                           // halfs a staged row (padded)
    constexpr int CPR = KB * 2;                               // 16-byte chunks a row a stage
    constexpr int TCH = 8 * TW / 4;                    // 16-byte chunks of a k tile's words for the program
    const LaneMap<K2> map(lane);
    const int NS = KT / KB;
    const uint32_t* tsrc = T + (size_t)nt0 * TW;
    // ldmatrix: lane l reads row (l & 7) + 8 ((l >> 3) & 1) of a 16-row tile, columns 8 (l >> 4) of a k tile
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lcol = (lane >> 4) * 8;

    float acc[G][4][4] = {};
    float split[G][4][4] = {};
    auto load = [&](int st) {
        const int slot = st % S;
        half* as = As + (size_t)slot * (16 * G) * LD;
        const int kb = st * KB * 16;
        for (int c = threadIdx.x; c < live * 16 * CPR; c += 128) {
            const int r = c / CPR, q = c % CPR;
            const int p = rows_sh[r];
            cp_async16(as + r * LD + q * 8, X + (size_t)(p < 0 ? 0 : p) * K + kb + q * 8, p >= 0);
        }
        uint32_t* ts = Ts + (size_t)slot * KB * 8 * TW;
        for (int c = threadIdx.x; c < KB * TCH; c += 128) {
            const int kk = c / TCH, q = c % TCH;
            cp_async16(ts + kk * 8 * TW + q * 4, tsrc + ((size_t)(st * KB + kk) * NTILES) * TW + q * 4, true);
        }
    };
#pragma unroll
    for (int st = 0; st < S - 1; ++st) {
        if (st < NS) load(st);
        cp_async_commit();
    }
    for (int st = 0; st < NS; ++st) {
        cp_async_wait<S - 2>();
        __syncthreads();                                      // stage st landed; every warp is done with st - 1
        if (st + S - 1 < NS) load(st + S - 1);
        cp_async_commit();
        const int slot = st % S;
        const half* as = As + (size_t)slot * (16 * G) * LD;
        const uint32_t* ts = Ts + (size_t)slot * KB * 8 * TW + (size_t)(2 * warp) * TW;
#pragma unroll
        for (int kk = 0; kk < KB; ++kk) {
            uint32_t bb[2][4];
            m2_decode<CB, K2>(ts + kk * 8 * TW, TW, map, lane, bb);
#pragma unroll
            for (int i = 0; i < G; ++i) {
                if (i < live) {
                    uint32_t a[4];
                    ldmatrix_x4(a, as + (size_t)(16 * i + lrow) * LD + kk * 16 + lcol);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const uint32_t bl[2] = {bb[j][0], bb[j][1]}, bh[2] = {bb[j][2], bb[j][3]};
                        mma16816(acc[i][2 * j], a, bl);
                        mma16816(acc[i][2 * j + 1], a, bh);
                    }
                }
            }
        }
        // Each original chain has 20 K tiles. Fold four chains, then four splits.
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
    cp_async_wait<0>();
}

template<int G, int S, bool Compact=false> __device__ __forceinline__ void gate(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work) {
    const int pair = blockIdx.z % nexp;
    const int u = work[pair*2];
    if (u >= ucount[0]) return;
    const int mb = work[pair*2+1] * ((Compact ? 2 : 4)/G) + blockIdx.x;
    const int mat = blockIdx.z / nexp;
    extern __shared__ __align__(16) unsigned char m2_smem[];
    __shared__ int rows_sh[(16 * G)];
    __shared__ int live_sh;
    if (threadIdx.x < (16 * G)) {
        const int m = mb * (16 * G) + threadIdx.x;
        const int code = m < maxm ? members[u * maxm + m] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;                               // members come first, so this block is empty
    if (threadIdx.x == 0) {
        int n = 0;
        while (n < (16 * G) && rows_sh[n] >= 0) ++n;
        live_sh = (n + 15) >> 4;
    }
    __syncthreads();
    const int live = live_sh;
    const half* X = mat ? X1 : X0;
    const int e = uids[u];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g8 = lane >> 2, t = lane & 3;
    const int nt0 = blockIdx.y * 8;
    half* As = reinterpret_cast<half*>(m2_smem);
    uint32_t* Ts = reinterpret_cast<uint32_t*>(m2_smem + S * (16 * G) * 72 * sizeof(half));

    float acc[G][4][4];
#pragma unroll
    for (int i = 0; i < G; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][q][c] = 0.f;

    switch (k2) {
#define TF_EXL3X_CASE(K2_)                                                                                      \
    case K2_:                                                                                                   \
        if constexpr (true)                                                                   \
            m2_slice<2, K2_, S, 4, G>(T, N >> 4, K >> 4, nt0, X, K, rows_sh, live, warp, lane, As, Ts, acc);       \
        else                                                                                                    \
            __trap();                                                                                           \
        break;
        TF_EXL3X_CASE(2)
        TF_EXL3X_CASE(3)
        TF_EXL3X_CASE(4)
        TF_EXL3X_CASE(5)
        TF_EXL3X_CASE(6)
        TF_EXL3X_CASE(7)
        TF_EXL3X_CASE(8)
        TF_EXL3X_CASE(9)
        TF_EXL3X_CASE(10)
        TF_EXL3X_CASE(11)
        TF_EXL3X_CASE(12)
        TF_EXL3X_CASE(13)
        TF_EXL3X_CASE(14)
        TF_EXL3X_CASE(15)
        TF_EXL3X_CASE(16)
#undef TF_EXL3X_CASE
        default:
            __trap();
    }
    // Z [mats, P, N]: rows g8 and g8 + 8 of each 16-row tile, columns 8 q + 2 t of the warp's 32
#pragma unroll
    for (int i = 0; i < G; ++i) {
        if (i >= live) break;
        const int pa = rows_sh[16 * i + g8], pb = rows_sh[16 * i + g8 + 8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = nt0 * 16 + warp * 32 + q * 8 + 2 * t;
            if (pa >= 0)
                *reinterpret_cast<float2*>(Z + ((size_t)mat * P + pa) * N + col) = make_float2(acc[i][q][0], acc[i][q][1]);
            if (pb >= 0)
                *reinterpret_cast<float2*>(Z + ((size_t)mat * P + pb) * N + col) = make_float2(acc[i][q][2], acc[i][q][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void gate16(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work) {gate<1,3>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work);}

template<int Mode> __device__ __forceinline__ void compact(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work) {
    const int pair = blockIdx.z % nexp;
    const int u = work[pair * 2];
    if (u < 0 || u >= ucount[0]) return;
    const int second = work[pair * 2 + 1] * 32 + 16;
    const bool dense = second < maxm && members[u * maxm + second] >= 0;
    if (dense) {
        if constexpr (Mode != 1) gate<2,2,true>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work);
    } else {
        if constexpr (Mode != 2) gate<1,2,true>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work);
    }
}
extern "C" __global__ __launch_bounds__(128) void gateMixed(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work) { compact<0>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work); }
extern "C" __global__ __launch_bounds__(128) void gateSparse(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work) { compact<1>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work); }
extern "C" __global__ __launch_bounds__(128) void gateDense(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work) { compact<2>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work); }
extern "C" __global__ __launch_bounds__(128) void gateDirect(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp, const int* work) { gate<1,3,true>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work); }
