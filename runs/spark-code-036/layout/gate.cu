// Derived from the MIT-licensed TensorFold experts_grouped.cuh.
#include <cuda_fp16.h>
#include <stdint.h>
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

__device__ __forceinline__ uint32_t load_pair(const half* x, bool ok) {
    return ok ? *reinterpret_cast<const uint32_t*>(x) : 0u;
}

template <int K2>
__device__ __forceinline__ void load_words(uint32_t (&dst)[Fmt<K2>::LW], const uint32_t* p, int lane) {
    constexpr int TW = Fmt<K2>::TW;
#pragma unroll
    for (int l = 0; l < Fmt<K2>::LW; ++l) {
        if constexpr ((TW % 32) == 0)
            dst[l] = __ldg(p + l * 32);
        else
            dst[l] = (l * 32 + lane < TW) ? __ldg(p + l * 32) : 0u;
    }
}

// One warp's k tiles [kt0, kt0 + nkt) of an expert matrix into acc, PF tiles in flight.
constexpr int MMA_ROWS = 64;        // member rows a program
constexpr int MMA_COLS = 64;        // columns a program
constexpr int MMA_KB = 4;           // k tiles a step (it divides every chain: 24 for GLM's gate/up, 8 for its down);
                                    // chains it does not divide (a TP2 DeepSeek-V4.1 rank's down: 18) take 2 a step
constexpr int MMA_STAGES = 3;       // row stages in flight
constexpr int MMA_LD = MMA_KB * 16 + 8;     // halfs a staged row (padded: ldmatrix rows fall in distinct banks)
constexpr int MMA_DEC = MMA_KB / 2;         // weight tiles a warp decodes a step (8 warps, 4 n16 tiles a k tile)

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

template <int CB, int K2, bool FOLD, int KB, bool BLOCKED>
__device__ __forceinline__ void mma_slice(const uint32_t* __restrict__ T, int NTILES, int KT, int per_range, int WK,
                                          int nt0, const half* __restrict__ X, int K, const int* rows_sh, bool live,
                                          int warp, int lane, half (&As)[MMA_STAGES][MMA_ROWS][KB * 16 + 8],
                                          uint4 (&bsh)[2][KB][4][32], float (&tot)[4][4]) {
    constexpr int MMA_DEC_ = KB / 2;                       // weight tiles a warp decodes a step
    constexpr int LW = Fmt<K2>::LW;
    const LaneMap<K2> map(lane);
    const size_t kstride = (BLOCKED ? 4u : (size_t)NTILES) * Fmt<K2>::TW;
    const int dk = (warp >> 2) * MMA_DEC_, dn = warp & 3;      // the tiles this warp decodes: k tiles dk .. of a step, n16 dn
    const uint32_t* tp = T + (BLOCKED ? (size_t)nt0 * KT + dk * 4 + dn : (size_t)dk * NTILES + nt0 + dn) * Fmt<K2>::TW + lane;
    const int rg = warp & 3, cg = warp >> 2;                  // its rows 16 rg .., its n16 tiles 2 cg, 2 cg + 1
    const int NS = KT / KB;
    // the staged chunks this thread copies: row tid / 4, 16 bytes (tid % 4) + 4 c of the step's KB * 16 columns
    constexpr int CPR = KB / 2;                           // chunks a thread a step
    const int crow = threadIdx.x >> 2, cpart = threadIdx.x & 3;
    const int cr = rows_sh[crow];
    const half* src = X + (size_t)(cr < 0 ? 0 : cr) * K + cpart * 8;
    // ldmatrix: lane l reads row (l & 7) + 8 ((l >> 3) & 1) of the warp's 16, columns 8 (l >> 4) of a k tile
    const int lrow = rg * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, lcol = (lane >> 4) * 8;

#pragma unroll
    for (int st = 0; st < MMA_STAGES - 1; ++st) {
        if (st < NS)
#pragma unroll
            for (int c = 0; c < CPR; ++c)
                cp_async16(&As[st][crow][(cpart + 4 * c) * 8], src + st * KB * 16 + 32 * c, cr >= 0);
        cp_async_commit();
    }
    uint32_t words[MMA_DEC_][LW];
#pragma unroll
    for (int d = 0; d < MMA_DEC_; ++d) load_words<K2>(words[d], tp + (size_t)d * kstride, lane);
#pragma unroll
    for (int d = 0; d < MMA_DEC_; ++d) {
        uint32_t b0[2], b1[2];
        decode_tile<CB, K2>(words[d], map, lane, b0, b1);
        bsh[0][dk + d][dn][lane] = make_uint4(b0[0], b0[1], b1[0], b1[1]);
    }
    if (NS > 1)
#pragma unroll
        for (int d = 0; d < MMA_DEC_; ++d) load_words<K2>(words[d], tp + (size_t)(KB + d) * kstride, lane);
    cp_async_wait<MMA_STAGES - 2>();
    __syncthreads();

    float acc[4][4], sacc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][c] = sacc[i][c] = 0.f;
    int left = per_range, wk = 0;                             // k tiles left in this chain; its place in the split

    for (int st = 0; st < NS; ++st) {
        const int buf = st & 1, stage = st % MMA_STAGES;
        {                                                     // the rows of the step MMA_STAGES - 1 ahead
            const int ahead = st + MMA_STAGES - 1;
            if (ahead < NS)
#pragma unroll
                for (int c = 0; c < CPR; ++c)
                    cp_async16(&As[ahead % MMA_STAGES][crow][(cpart + 4 * c) * 8],
                               src + (size_t)ahead * KB * 16 + 32 * c, cr >= 0);
            cp_async_commit();
        }
        uint32_t fr[MMA_DEC_][4];                              // the next step's tiles (their words came a step ago)
        if (st + 1 < NS) {
#pragma unroll
            for (int d = 0; d < MMA_DEC_; ++d) {
                uint32_t b0[2], b1[2];
                decode_tile<CB, K2>(words[d], map, lane, b0, b1);
                fr[d][0] = b0[0]; fr[d][1] = b0[1]; fr[d][2] = b1[0]; fr[d][3] = b1[1];
            }
            if (st + 2 < NS)
#pragma unroll
                for (int d = 0; d < MMA_DEC_; ++d)
                    load_words<K2>(words[d], tp + (size_t)((st + 2) * KB + d) * kstride, lane);
        }
        if (live) {
#pragma unroll
            for (int kk = 0; kk < KB; ++kk) {
                uint32_t a[4];
                ldmatrix_x4(a, &As[stage][lrow][kk * 16 + lcol]);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint4 b = bsh[buf][kk][2 * cg + j][lane];
                    const uint32_t bl[2] = {b.x, b.y}, bh[2] = {b.z, b.w};
                    mma16816(acc[2 * j], a, bl);
                    mma16816(acc[2 * j + 1], a, bh);
                }
            }
        }
        left -= KB;
        if (left == 0) {                                      // a chain ends: into its split's sum, in order
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sacc[i][c] = wk == 0 ? acc[i][c] : sacc[i][c] + acc[i][c];
                    acc[i][c] = 0.f;
                }
            left = per_range;
            if (++wk == WK) {                                 // a split ends
                wk = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int c = 0; c < 4; ++c) tot[i][c] = FOLD ? tot[i][c] + sacc[i][c] : sacc[i][c];
            }
        }
        if (st + 1 < NS)
#pragma unroll
            for (int d = 0; d < MMA_DEC_; ++d)
                bsh[buf ^ 1][dk + d][dn][lane] = make_uint4(fr[d][0], fr[d][1], fr[d][2], fr[d][3]);
        cp_async_wait<MMA_STAGES - 2>();                     // this thread's copies for the next step have landed
        __syncthreads();
    }
}

template <int CB, int LO, int HI, bool FOLD, int KB, bool BLOCKED>
__device__ __forceinline__ void nativeMma(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp,
    const int* __restrict__ work) {
    // the work list (as grouped_rows_kernel's): grid.z walks (expert place, 64-row member block) pairs
    const int zz = (int)(blockIdx.z % nexp);
    const int u = work ? work[2 * zz] : zz;
    if (u >= ucount[0]) return;
    const int mb = work ? work[2 * zz + 1] : (int)blockIdx.x;
    const int mat = (int)(blockIdx.z / nexp);
    const half* X = mat ? X1 : X0;
    const int e = uids[u];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g8 = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;
    const int per_range = KT / (SK * WK);

    __shared__ int rows_sh[MMA_ROWS];
    // the staged rows and two steps' B fragments ([step][k tile][n16][lane]): static up to 4 k tiles a step, dynamic
    // at 6 (64.5 KB, past the 48 KB of static shared memory; the launcher sets the attribute)
    using AsT = half[MMA_STAGES][MMA_ROWS][KB * 16 + 8];
    using BsT = uint4[2][KB][4][32];
    constexpr bool DYN = KB > 4;
    __shared__ __align__(16) half As_s[DYN ? 1 : MMA_STAGES][DYN ? 1 : MMA_ROWS][DYN ? 8 : KB * 16 + 8];
    __shared__ uint4 bsh_s[DYN ? 1 : 2][DYN ? 1 : KB][4][32];
    extern __shared__ __align__(16) unsigned char mma_dyn[];
    AsT& As = DYN ? *reinterpret_cast<AsT*>(mma_dyn) : *reinterpret_cast<AsT*>(&As_s[0][0][0]);
    BsT& bsh = DYN ? *reinterpret_cast<BsT*>(mma_dyn + sizeof(AsT)) : *reinterpret_cast<BsT*>(&bsh_s[0][0][0][0]);
    for (int i = threadIdx.x; i < MMA_ROWS; i += 256) {
        const int m = mb * MMA_ROWS + i;
        const int code = m < maxm ? members[u * maxm + m] : -1;
        rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;                               // members come first, so this block is empty
    const int rg = warp & 3, cg = warp >> 2;
    const int r0 = rows_sh[rg * 16 + g8], r1 = rows_sh[rg * 16 + g8 + 8];
    const bool live = rows_sh[rg * 16] >= 0;                  // the warp has rows (they are a prefix)
    const int nt0 = blockIdx.y * (MMA_COLS / 16);

    float tot[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < 4; ++c) tot[i][c] = 0.f;

    switch (k2) {
#define TF_EXL3X_CASE(K2_)                                                                                      \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                   \
            mma_slice<CB, K2_, FOLD, KB, BLOCKED>(T, NTILES, KT, per_range, WK, nt0, X, K, rows_sh, live, warp, lane, As, bsh, \
                                     tot);                                                                      \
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
    if (!live) return;
    // Z [mats, 1, P, N]: rows g8 and g8 + 8 of the warp's 16, columns 8 i + 2 t of its 32
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = nt0 * 16 + cg * 32 + i * 8 + 2 * t;
        if (r0 >= 0)
            *reinterpret_cast<float2*>(Z + ((size_t)mat * P + r0) * N + col) = make_float2(tot[i][0], tot[i][1]);
        if (r1 >= 0)
            *reinterpret_cast<float2*>(Z + ((size_t)mat * P + r1) * N + col) = make_float2(tot[i][2], tot[i][3]);
    }
}

extern "C" __global__ __launch_bounds__(256) void layout_stock(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp,
    const int* __restrict__ work) { nativeMma<2,2,16,true,4,false>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work); }
extern "C" __global__ __launch_bounds__(256) void layout_blocked(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int WK, int maxm, int slots, int nexp,
    const int* __restrict__ work) { nativeMma<2,2,16,true,4,true>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work); }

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
