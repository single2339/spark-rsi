/*
MIT License

Copyright (c) 2026 cuda-exl3 contributors

Portions of cuda_exl3/csrc/ (exl3_codebook.cuh, exl3_dq.cuh, and the fragment /
PTX / Hadamard primitives in exl3_common.cuh and exl3_had.cuh) are derived from
ExLlamaV3, Copyright (c) turboderp, also MIT licensed:
https://github.com/turboderp-org/exllamav3

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Shared device-side primitives for the EXL3 kernels.
//
// The tensor-core fragment types, the PTX wrappers and the codebook/trellis
// decoders below follow ExLlamaV3 (https://github.com/turboderp-org/exllamav3,
// MIT licence, (c) turboderp). The EXL3 bit-packing and the procedural codebook
// are part of the on-disk format, so these have to match it exactly.

#include <cstdio>
#include <cstring>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cstdint>

// ---------------------------------------------------------------------------
// Fragment types for mma.m16n8k16
// ---------------------------------------------------------------------------

template <typename T, int n>
struct Vec
{
    T elems[n];
    __device__ T& operator[](int i) { return elems[i]; }
    __device__ const T& operator[](int i) const { return elems[i]; }
};

// Device properties, cached per device. These used to be queried on device 0
// on every call: wrong on a multi-GPU job where the ranks are not device 0, and
// a driver round trip in the split-k decision path.
inline int exl3_dev_attr(cudaDeviceAttr attr, int fallback)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return fallback;
    static int cache[64][2] = {};
    const int slot = (attr == cudaDevAttrMultiProcessorCount) ? 0 : 1;
    const bool cacheable = dev >= 0 && dev < 64;
    if (cacheable && cache[dev][slot]) return cache[dev][slot];
    int v = 0;
    if (cudaDeviceGetAttribute(&v, attr, dev) != cudaSuccess || v <= 0) v = fallback;
    if (cacheable) cache[dev][slot] = v;
    return v;
}

inline int exl3_dev_sms() { return exl3_dev_attr(cudaDevAttrMultiProcessorCount, 128); }
inline int exl3_dev_l2()  { return exl3_dev_attr(cudaDevAttrL2CacheSize, 8 << 20); }

// Knob lookup with a deprecation path: these were VLLM_EXL3_* when this was a
// vLLM-only plugin, so the old spelling still resolves.
inline const char* exl3_env(const char* name)
{
    if (const char* v = getenv(name)) return v;
    if (strncmp(name, "CUDA_EXL3_", 10) == 0) {
        char legacy[128];
        snprintf(legacy, sizeof(legacy), "VLLM_EXL3_%s", name + 10);
        return getenv(legacy);
    }
    return nullptr;
}

using FragA = Vec<half2, 4>;   // 16x16 A fragment
using FragB = Vec<half2, 2>;   // 16x8  B fragment
using FragC = Vec<float, 4>;   // 16x8  fp32 accumulator
using FragC_h = Vec<half2, 2>; // 16x8  fp16 accumulator (half the registers)

union half2_uint32
{
    uint32_t as_uint32;
    half2 as_half2;
    __device__ half2_uint32(uint32_t val) : as_uint32(val) {}
    __device__ half2_uint32(half2 val) : as_half2(val) {}
    __device__ half2_uint32() : as_uint32(0) {}
};

union half_uint16
{
    uint16_t as_uint16;
    half as_half;
    __device__ half_uint16(uint16_t val) : as_uint16(val) {}
    __device__ half_uint16(half val) : as_half(val) {}
    __device__ half_uint16() : as_uint16(0) {}
};

// ---------------------------------------------------------------------------
// PTX wrappers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k16(const FragA& a, const FragB& b, FragC& c)
{
    const uint32_t* A = reinterpret_cast<const uint32_t*>(&a);
    const uint32_t* B = reinterpret_cast<const uint32_t*>(&b);
    float* C = reinterpret_cast<float*>(&c);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}

// fp16-accumulate variant. Note there is no bf16 accumulator for mma: bf16
// inputs always accumulate to fp32. fp16 in / fp16 out is the only form that
// actually halves the accumulator register cost, which is what buys a larger M
// tile (and so more MMA work per dequantized weight).
__device__ __forceinline__ void mma_m16n8k16_h(const FragA& a, const FragB& b, FragC_h& c)
{
    const uint32_t* A = reinterpret_cast<const uint32_t*>(&a);
    const uint32_t* B = reinterpret_cast<const uint32_t*>(&b);
    uint32_t* C = reinterpret_cast<uint32_t*>(&c);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(C[0]), "+r"(C[1])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* glob_ptr)
{
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2;\n" ::"r"(smem),
                 "l"(glob_ptr), "n"(16));
}

__device__ __forceinline__ void cp_async_fence()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int n>
__device__ __forceinline__ void cp_async_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}

__device__ __forceinline__ void cp_async_wait_all()
{
    asm volatile("cp.async.wait_all;\n" ::);
}

// Load four 8x8 b16 tiles straight into mma A-fragment layout.
// bf16 inputs, fp32 accumulate. The fp16 form above cannot be reused for
// attention: bf16 and fp16 have different exponent widths, so reinterpreting
// one as the other silently rescales every value.
__device__ __forceinline__ void mma_m16n8k16_bf16(const FragA& a, const FragB& b,
                                                  FragC& c)
{
    const uint32_t* A = reinterpret_cast<const uint32_t*>(&a);
    const uint32_t* B = reinterpret_cast<const uint32_t*>(&b);
    float* C = reinterpret_cast<float*>(&c);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}

__device__ __forceinline__ void ldsm4(FragA& frag_a, const void* smem_ptr)
{
    uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem));
}

// Same, but transposing each 8x8 tile. O += P @ V wants V as [dim][key] while
// the cache holds [key][dim]; .trans supplies the transpose for free.
__device__ __forceinline__ void ldsm4_trans(FragA& frag_a, const void* smem_ptr)
{
    uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

// ---------------------------------------------------------------------------
// Bitfield extraction helpers used by the trellis decoder
// ---------------------------------------------------------------------------

static __forceinline__ __device__ uint32_t bfe64(uint32_t lo, uint32_t hi, int offset, int length)
{
    uint64_t value = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    uint64_t result64;
    asm("bfe.u64 %0, %1, %2, %3;" : "=l"(result64) : "l"(value), "r"(offset), "r"(length));
    return static_cast<uint32_t>(result64);
}

#define FSHF_IMM(dst, lo, hi, imm) \
    asm("shf.r.wrap.b32 %0, %1, %2, " #imm ";" : "=r"(dst) : "r"(lo), "r"(hi))
#define BFE16_IMM(dst, src, imm) \
    asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

// Predicated 16-byte async copy: when `pred` is false the destination is
// zero-filled instead (cp.async's src-size operand), which is what out-of-range
// rows of an A tile need.
__device__ __forceinline__ void cp_async16_pred(void* smem_ptr, const void* glob_ptr, bool pred)
{
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(smem),
                 "l"(glob_ptr), "n"(16), "r"(src_size));
}
// Vendored from ExLlamaV3 (https://github.com/turboderp-org/exllamav3), MIT licence,
// (c) turboderp. This decodes the on-disk EXL3 format and must match it exactly.

// This used to force integer MAD on sm_86 via inline asm, which outperformed the IMUL emitted by older
// nvcc versions on the RTX 3090. As of CUDA 13.2 the workaround has inverted: the plain multiply is ~4%
// faster end-to-end at m=1. Kept as a hook in case it regresses again.
template <uint32_t w>
__device__ __forceinline__
uint32_t mul_const_u32(uint32_t x)
{
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
        uint32_t r;
        asm volatile (
            "{ .reg .u32 z,t;"
            "  mov.u32 t, %laneid;"   // runtime SR
            "  sub.u32 z, t, t;"      // z = 0 but data-dependent
            "  mad.lo.u32 %0, %1, %2, z;"
            "}"
            : "=r"(r)
            : "r"(x), "n"(w));
        return r;
    #else
        return x * w;
    #endif
}

// Decode two mul1 (cb 2) codebook entries from precomputed products x0 = idx0 * 0x83DCD12D,
// x1 = idx1 * 0x83DCD12D
__device__ inline half2 decode_mul1_product_2(uint32_t x0, uint32_t x1)
{
    const uint32_t acc = 0x6400u;  // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
    // uint32_t sum0;
    // uint32_t sum1;
    // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum0) : "r"(x0), "r"(0), "r"(acc) : );
    // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum1) : "r"(x1), "r"(0), "r"(acc) : );
    uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
    half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));  //  0.00677 = 1/147.7
    half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));  // -10.39 = (-1024.0 - 510.0) * k_inv_h
    half_uint16 h0((uint16_t) sum0);
    half_uint16 h1((uint16_t) sum1);
    return __hfma2(__halves2half2(h0.as_half, h1.as_half), k_inv_h2, k_bias_h2);
}

// Ditto mcg (cb 1)
__device__ inline half2 decode_mcg_product_2(uint32_t x0, uint32_t x1)
{
    asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    half2_uint32 xu0(x0);
    half2_uint32 xu1(x1);
    half2 d0 = __lows2half2(xu0.as_half2, xu1.as_half2);
    half2 d1 = __highs2half2(xu0.as_half2, xu1.as_half2);
    return __hadd2(d0, d1);
}

template <int cb>
__device__ inline half decode_3inst(uint32_t x)
{
    if constexpr (cb == 0)
    {
        x *= 89226354u;
        x += 64248484u;
        asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
        half2_uint32 xu(x);
        return __hadd(__low2half(xu.as_half2), __high2half(xu.as_half2));
    }
    if constexpr (cb == 1)
    {
        x *= 0xCBAC1FEDu;
        // x = mul_const_u32<0xCBAC1FEDu>(x);

        asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
        half2_uint32 xu(x);
        return __hadd(__low2half(xu.as_half2), __high2half(xu.as_half2));
    }
    if constexpr (cb == 2)
    {
        x *= 0x83DCD12Du;
        const uint32_t acc = 0x6400u;  // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
        // Byte sum via dp4a, bit-identical to the previous vabsdiff4(x, 0, acc) but native on Blackwell
        // where vabsdiff4 is emulated. dp4a also wins om Ampere now, possibly after compiler changes, and ties on Ada
        // uint32_t sum;
        // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum) : "r"(x), "r"(0), "r"(acc) : );
        uint32_t sum = __dp4a(x, 0x01010101u, acc);
        const __half k_inv_h = __ushort_as_half(0x1eee);  //  0.00677 = 1/147.7
        const __half k_bias_h = __ushort_as_half(0xc931);  // -10.39 = (-1024.0 - 510.0) * k_inv_h
        half_uint16 h((uint16_t) sum);
        return __hfma(h.as_half, k_inv_h, k_bias_h);
    }
}

template <int cb>
__device__ inline half2 decode_3inst_2(uint32_t x0, uint32_t x1)
{
    if constexpr (cb == 0)
    {
        x0 *= 89226354u;
        x1 *= 89226354u;
        x0 += 64248484u;
        x1 += 64248484u;
        asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
        asm ("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
        half2_uint32 xu0(x0);
        half2_uint32 xu1(x1);
        half2 d0 = __lows2half2(xu0.as_half2, xu1.as_half2);
        half2 d1 = __highs2half2(xu0.as_half2, xu1.as_half2);
        return __hadd2(d0, d1);
    }
    if constexpr (cb == 1)
    {
        // x0 = mul_const_u32<0xCBAC1FEDu>(x0);
        // x1 = mul_const_u32<0xCBAC1FEDu>(x1);
        x0 *= 0xCBAC1FEDu;
        x1 *= 0xCBAC1FEDu;
        return decode_mcg_product_2(x0, x1);
    }
    if constexpr (cb == 2)
    {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        return decode_mul1_product_2(x0, x1);
    }
}

template <int cb>
__device__ inline float decode_3inst_f(uint64_t x)
{
    return __half2float(decode_3inst<cb>(x));
}

template <int cb>
__device__ inline float decode_3inst_f_diff(uint64_t x, float d)
{
    return __half2float(decode_3inst<cb>(x)) - d;
}

// "2MAD" procedural codebook, much more overhead than 3INST, slightly better distribution at 2bpw
// Not used currently

//__device__ inline half decode_2mad(uint64_t x)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    half y = __hmul(__int2half_rn(c), __float2half_rn(0.008415));
//    return y;
//}
//
//__device__ inline float decode_2mad_f(uint64_t x)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    float y = __int2float_rn(c) * 0.008415f;
//    return y;
//}
//
//__device__ inline float decode_2mad_f_diff(uint64_t x, float d)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    float y = fma(__int2float_rn(c), 0.008415f, -d);
//    return y;
//}
// Vendored from ExLlamaV3 (https://github.com/turboderp-org/exllamav3), MIT licence,
// (c) turboderp. This decodes the on-disk EXL3 format and must match it exactly.


__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift)
{
     uint64_t merged = ((uint64_t)a << 32) | (uint64_t) b;
     return (uint32_t)(merged >> shift);

    // Conditional funnel shift is somehow no longer faster
    // if (shift < 32) return __funnelshift_r(b, a, shift);
    // return a >> (shift - 32);
}

template <int bits, int cb>
__device__ __forceinline__ half dq(const uint32_t* ptr, int t_offset)
{
    int b0 = t_offset * bits + bits - 16 + 256 * bits;  // bit index, start of word0
    int b1 = b0 + 16;                                   // bit index, end of word0
    int i0 = b0 / 32;                                   // uint32 containing first bit of word0
    int i1 = (b1 - 1) / 32;                             // uint32 containing last bit of word0, may be == i0
    int s0 = (i1 + 1) * 32 - b1;                        // shift value to align word1 to 32-bit boundary

    // Load 32 or 64 bits containing word0
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i1 % (bits * 256 / 32)];

    // Shift into place
    uint32_t w0 = __funnelshift_r(b, a, s0) & 0xffff;
    return decode_3inst<cb>(w0);
}

template <int bits, int cb>
__device__ __forceinline__ half2 dq2(const uint32_t* ptr, int t_offset)
{
    int b0 = t_offset * bits + bits - 16 + 256 * bits;  // bit index, start of word0
    int b1 = b0 + 16;                                   // bit index, end of word0
    int i0 = b0 / 32;                                   // uint32 containing first bit of word0
    int i1 = (b1 - 1) / 32;                             // uint32 containing last bit of word0, may be == i0
    int s0 = (i1 + 1) * 32 - b1;                        // shift value to align word1 to 32-bit boundary

    // Load 32 or 64 bits containing word0
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i1 % (bits * 256 / 32)];

    // Shift into place
    uint32_t w1 = __funnelshift_r(b, a, s0)        & 0xffff;
    uint32_t w0 = __funnelshift_r(b, a, s0 + bits) & 0xffff;
    return decode_3inst_2<cb>(w0, w1);
}

template <int bits, int cb>
__device__ __forceinline__ void dq4(const uint32_t* ptr, int t_offset, FragB& frag)
{
    int b0 = (t_offset + 257) * bits - 16;      // start of first word
    int b1 = b0 + 3 * bits;                     // start of last word
    int b2 = b1 + 16;                           // end of last word
    int i0 = b0 / 32;                           // uint32 containing first bit of first word
    int i2 = (b2 - 1) / 32;                     // uint32 containing last bit of last word, may be == i0
    int s2 = (i2 + 1) * 32 - b2;                // shift value to align last word to 32-bit boundary

    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    uint32_t w3 = fshift(b, a, s2)            & 0xffff;
    uint32_t w2 = fshift(b, a, s2 + bits)     & 0xffff;
    uint32_t w1 = fshift(b, a, s2 + bits * 2) & 0xffff;
    uint32_t w0 = fshift(b, a, s2 + bits * 3) & 0xffff;
    half2 d0d1 = decode_3inst_2<cb>(w0, w1);
    half2 d2d3 = decode_3inst_2<cb>(w2, w3);
    frag[0] = d0d1;
    frag[1] = d2d3;
}

template <int bits, int cb>
__device__ __forceinline__ void dq2x2(const uint32_t* ptr, int t_offset, FragB& frag)
{
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int b0 = (t_offset + 2 * i + 257) * bits - 16;  // start of first word
        int b1 = b0 + 1 * bits;                         // start of last word
        int b2 = b1 + 16;                               // end of last word
        int i0 = b0 / 32;                               // uint32 containing first bit of first word
        int i2 = (b2 - 1) / 32;                         // uint32 containing last bit of last word, may be == i0
        int s2 = (i2 + 1) * 32 - b2;                    // shift value to align last word to 32-bit boundary

        uint32_t a = ptr[i0 % (bits * 256 / 32)];
        uint32_t b = ptr[i2 % (bits * 256 / 32)];
        uint32_t w1 = fshift(b, a, s2)        & 0xffff;
        uint32_t w0 = fshift(b, a, s2 + bits) & 0xffff;
        half2 d0d1 = decode_3inst_2<cb>(w0, w1);
        frag[i] = d0d1;
    }
}

template <int bits, int cb, int align>
__device__ __forceinline__ void dq8(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    int b1 = (t_offset + 257) * bits;               // end of first word
    int b0 = b1 - 16;                               // start of first word
    int b2 = b1 + bits * 7;
    int i0 = b0 / 32;                               // uint32 containing first bit of word0
    int i2 = (b2 - 1) / 32;                         // uint32 containing last bit of word0, may be == i0
    int s2 = (i2 + 1) * 32 - b2;                    // shift value to align last word to 32-bit boundary

    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (align == 1)
    {
        w7 = fshift(b, a, s2);
        w6 = fshift(b, a, s2 + bits);
        w5 = fshift(b, a, s2 + bits * 2);
        w4 = fshift(b, a, s2 + bits * 3);
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = fshift(b, a, s2 + bits * 5);
        w1 = fshift(b, a, s2 + bits * 6);
        w0 = fshift(b, a, s2 + bits * 7);
    }
    if constexpr (align == 2)
    {
        w7 = fshift(b, a, s2);
        w6 = w7 >> bits;
        w5 = fshift(b, a, s2 + bits * 2);
        w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits;
        w1 = fshift(b, a, s2 + bits * 6);
        w0 = w1 >> bits;
    }
    if constexpr (align == 4)
    {
        w7 = fshift(b, a, s2);
        w6 = w7 >> bits;
        w5 = w6 >> bits;
        w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits;
        w1 = w2 >> bits;
        w0 = w1 >> bits;
    }
    if constexpr (align == 8)
    {
        w7 = fshift(b, a, s2);
        w6 = w7 >> bits;
        w5 = w6 >> bits;
        w4 = w5 >> bits;
        w3 = w4 >> bits;
        w2 = w3 >> bits;
        w1 = w2 >> bits;
        w0 = w1 >> bits;
    }
    half2 d0d1 = decode_3inst_2<cb>(w0 & 0xffff, w1 & 0xffff);
    half2 d2d3 = decode_3inst_2<cb>(w2 & 0xffff, w3 & 0xffff);
    half2 d4d5 = decode_3inst_2<cb>(w4 & 0xffff, w5 & 0xffff);
    half2 d6d7 = decode_3inst_2<cb>(w6 & 0xffff, w7 & 0xffff);
    frag0[0] = d0d1;
    frag0[1] = d2d3;
    frag1[0] = d4d5;
    frag1[1] = d6d7;
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_4bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, s, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 3;
    i0 = (i1 + 31) & 31;
    a = ptr[i0];
    b = ptr[i1];
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_2bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 4;
    i0 = (i1 + 15) & 15;
    a = ptr[i0];
    b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 2);
    BFE16_IMM(w5, b, 4);
    BFE16_IMM(w4, b, 6);
    BFE16_IMM(w3, b, 8);
    BFE16_IMM(w2, b, 10);
    BFE16_IMM(w1, b, 12);
    BFE16_IMM(w0, b, 14);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_1bit(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 5;
    i0 = (i1 + 7) & 7;
    a = ptr[i0];
    b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 24));
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 1);
    BFE16_IMM(w5, b, 2);
    BFE16_IMM(w4, b, 3);
    BFE16_IMM(w3, b, 4);
    BFE16_IMM(w2, b, 5);
    BFE16_IMM(w1, b, 6);
    BFE16_IMM(w0, b, 7);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}


template <int cb>
__device__ __forceinline__ void dq8_aligned_4bits_bfe64(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    int i1 = t_offset / 8;
    int i0 = (i1 + 31) % 32;
    uint32_t a = ptr[i0];
    uint32_t b = ptr[i1];
    uint32_t w7 = bfe64(b, a, 0, 16);
    uint32_t w6 = bfe64(b, a, 4, 16);
    uint32_t w5 = bfe64(b, a, 8, 16);
    uint32_t w4 = bfe64(b, a, 12, 16);
    uint32_t w3 = bfe64(b, a, 16, 16);
    uint32_t w2 = bfe64(b, a, 20, 16);
    uint32_t w1 = bfe64(b, a, 24, 16);
    uint32_t w0 = bfe64(b, a, 28, 16);
    frag0[0] = decode_3inst_2<cb>(w0, w1);
    frag0[1] = decode_3inst_2<cb>(w2, w3);
    frag1[0] = decode_3inst_2<cb>(w4, w5);
    frag1[1] = decode_3inst_2<cb>(w6, w7);
}

template <int bits, int cb>
__device__ __forceinline__ void dq_dispatch(const uint32_t* ptr, int idx, FragB& frag0, FragB& frag1)
{
    if constexpr (bits == 1)
    {
        dq8_aligned_1bit<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 2)
    {
        dq8_aligned_2bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 3)
    {
        dq8<bits, cb, 4>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 4)
    {
        dq8_aligned_4bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 5)
    {
        dq4<bits, cb>(ptr, idx, frag0);
        dq4<bits, cb>(ptr, idx + 4, frag1);
    }
    else if constexpr (bits == 6)
    {
        dq4<bits, cb>(ptr, idx, frag0);
        dq4<bits, cb>(ptr, idx + 4, frag1);
    }
    else if constexpr (bits == 7)
    {
        dq2x2<bits, cb>(ptr, idx, frag0);
        dq2x2<bits, cb>(ptr, idx + 4, frag1);
    }
    else if constexpr (bits == 8)
    {
        dq4<bits, cb>(ptr, idx, frag0);
        dq4<bits, cb>(ptr, idx + 4, frag1);
    }
}
namespace cuda_exl3 {
template <bool H_ACC>
struct Acc;

template <>
struct Acc<false>
{
    using T = FragC;
    __device__ __forceinline__ static void zero(T& c)
    {
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = 0.0f;
    }
    __device__ __forceinline__ static void mma(const FragA& a, const FragB& b, T& c)
    {
        mma_m16n8k16(a, b, c);
    }
    __device__ __forceinline__ static half geth(const T& c, int i)
    {
        return __float2half(c[i]);
    }
    __device__ __forceinline__ static float getf(const T& c, int i) { return c[i]; }
};

template <int BITS, int CB, int BM, int BN, int BK, int NWARPS, int STAGES, int WARP_N_>
struct GemmCfg
{
    static constexpr int NTHREADS = NWARPS * 32;
    static constexpr int WARPS_N = BN / WARP_N_;
    static constexpr int WARPS_M = NWARPS / WARPS_N;
    static constexpr int WARP_M = BM / WARPS_M;
    static constexpr int WARP_N = WARP_N_;
    static constexpr int MBLK = WARP_M / 16;             // m16n8k16 blocks
    static constexpr int NBLK = WARP_N / 8;
    static constexpr int KSTEPS = BK / 16;
    static constexpr int A_COLS = BK / 8;                // int4 per A row
    // ldmatrix reads 8 rows at one column offset, so those 8 rows must land on
    // 8 distinct bank groups.
    //
    // With BK=64 an A row is exactly 128 B = 32 banks, and an 8-way XOR swizzle
    // achieves that with no padding at all (this is what Marlin does). With
    // BK=32 a row is only 64 B, giving 4 columns to permute -- not enough for 8
    // rows, and no XOR can fix it -- so there we pad the stride by one 16-byte
    // element instead (80 B -> banks 0,20,8,28,16,4,24,12).
    static constexpr bool A_SWIZZLE = (A_COLS >= 8);
    static constexpr int A_STRIDE = A_SWIZZLE ? A_COLS : A_COLS + 1;
    static constexpr int NTILES = BN / 16;               // B tiles per k step
    static constexpr int TILE_U32 = 8 * BITS;            // uint32 per 16x16 tile
    static constexpr int TILE_I4 = 2 * BITS;             // int4 per 16x16 tile

    static constexpr int SH_A_I4 = BM * A_STRIDE;        // int4
    static constexpr int SH_B_I4 = KSTEPS * NTILES * TILE_I4;
    static constexpr int SH_STAGE_I4 = SH_A_I4 + SH_B_I4;

    static constexpr int C_STRIDE = BN + 8;              // pad: bank conflicts
    static constexpr int SH_C_BYTES = BM * C_STRIDE * 2;
    static constexpr int SH_PIPE_BYTES = STAGES * SH_STAGE_I4 * 16;

    // Split-k stages fp32 partials in shared so the atomics into the global
    // accumulator come out coalesced. Only worth the shared memory for the small
    // BM values split-k actually uses; BM=128 falls back to direct atomics.
    static constexpr bool SPLIT_STAGED = BM <= 64;
    static constexpr int F_STRIDE = BN + 4;
    static constexpr int SH_F_BYTES = SPLIT_STAGED ? BM * F_STRIDE * 4 : 0;

    static constexpr int MAX2(int a, int b) { return a > b ? a : b; }
    static constexpr int SMEM = MAX2(MAX2(SH_PIPE_BYTES, SH_C_BYTES), SH_F_BYTES);
};

template<int BITS,int BM> __device__ __forceinline__ void routed(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int k, int n, int p, int sk, int wk, int maxm, int slots, int nexp, const int* work, int u, int expert, int tile, int mat) {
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
    // ---- global -> shared staging -----------------------------------------
    auto load_stage = [&](int stage, int k0) {
        int4* sh = smem + stage * Cfg::SH_STAGE_I4;
        int4* sh_a = sh;
        int4* sh_b = sh + Cfg::SH_A_I4;

        // A tile: BM rows x BK halfs, XOR-swizzled so ldmatrix is conflict-free
#pragma unroll
        for (int i = t; i < BM * Cfg::A_COLS; i += Cfg::NTHREADS)
        {
            int row = i / Cfg::A_COLS;
            int c = i % Cfg::A_COLS;
            int grow = row_map[row];
            int cw = Cfg::A_SWIZZLE ? (c ^ (row & (Cfg::A_COLS - 1))) : c;
            const bool real = grow >= 0;
            const int4* src = ((const int4*) A) + (size_t) (real ? grow : 0) * (k / 8) + k0 / 8 + c;
            // A routed block is block_m rows, but decode routes about one row to
            // each expert, so most rows are padding carrying zeros. cp.async
            // with a zero source size zero-fills, which is exactly what those
            // rows must hold, so skip the fetch. At 16 rows per block with one
            // live row that is 15/16 of this tile's traffic, and the transform
            // kernel no longer has to write them either.
            cp_async16_pred(sh_a + row * Cfg::A_STRIDE + cw, src, real);
        }

        // B tiles: KSTEPS x NTILES packed 16x16 trellis tiles
#pragma unroll
        for (int i = t; i < Cfg::SH_B_I4; i += Cfg::NTHREADS)
        {
            int chunk = i % Cfg::TILE_I4;
            int tile = i / Cfg::TILE_I4;
            int ks = tile / Cfg::NTILES;
            int nt = tile % Cfg::NTILES;
            const int4* src = ((const int4*) Bq) +
                              ((size_t) (k0 / 16 + ks) * n_tiles_full +
                               (n_off + n0) / 16 + nt) * Cfg::TILE_I4 + chunk;
            cp_async16(sh_b + tile * Cfg::TILE_I4 + chunk, src);
        }
    };

    using A_ = Acc<false>;
    typename A_::T frag_c[Cfg::MBLK][Cfg::NBLK], partial[Cfg::MBLK][Cfg::NBLK]{}, total[Cfg::MBLK][Cfg::NBLK]{};
#pragma unroll
    for (int i = 0; i < Cfg::MBLK; ++i)
#pragma unroll
        for (int j = 0; j < Cfg::NBLK; ++j) A_::zero(frag_c[i][j]);

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
    {
        if (kt_begin + s < kt_end) load_stage(s, (kt_begin + s) * BK);
        cp_async_fence();
    }

    // ---- main loop ---------------------------------------------------------
    for (int kt = kt_begin; kt < kt_end; ++kt)
    {
        int slot = (kt - kt_begin) % STAGES;
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        // Prefetch into the buffer just retired by iteration kt-1.
        int nxt_kt = kt + STAGES - 1;
        if (nxt_kt < kt_end) load_stage((nxt_kt - kt_begin) % STAGES, nxt_kt * BK);
        cp_async_fence();

        const int4* sh = smem + slot * Cfg::SH_STAGE_I4;
        const int4* sh_a = sh;
        const uint32_t* sh_b = (const uint32_t*) (sh + Cfg::SH_A_I4);

#pragma unroll
        for (int ks = 0; ks < Cfg::KSTEPS; ++ks)
        {
            FragA frag_a[Cfg::MBLK];
#pragma unroll
            for (int mb = 0; mb < Cfg::MBLK; ++mb)
            {
                // ldmatrix.x4 addressing: lane -> (row, 8-col group)
                int r = (lane & 7) + 8 * ((lane >> 3) & 1);
                int R = warp_m * Cfg::WARP_M + mb * 16 + r;
                int c = ks * 2 + (lane >> 4);
                int cw = Cfg::A_SWIZZLE ? (c ^ (R & (Cfg::A_COLS - 1))) : c;
                ldsm4(frag_a[mb], sh_a + R * Cfg::A_STRIDE + cw);
            }

            FragB frag_b[Cfg::NBLK];
#pragma unroll
            for (int nb = 0; nb < Cfg::NBLK; nb += 2)
            {
                // One 16x16 trellis tile decodes to two n8 B fragments.
                int nt = (warp_n * Cfg::WARP_N + nb * 8) / 16;
                const uint32_t* tile =
                    sh_b + (ks * Cfg::NTILES + nt) * Cfg::TILE_U32;
                dq_dispatch<BITS, CB>(tile, lane << 3, frag_b[nb], frag_b[nb + 1]);
            }

#pragma unroll
            for (int mb = 0; mb < Cfg::MBLK; ++mb)
#pragma unroll
                for (int nb = 0; nb < Cfg::NBLK; ++nb)
                    A_::mma(frag_a[mb], frag_b[nb], frag_c[mb][nb]);
        }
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
        }
    }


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
extern "C" __global__ __launch_bounds__(128) void routed16(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int k, int n, int p, int sk, int wk, int maxm, int slots, int nexp, const int* work) {
    const int mat=blockIdx.z/nexp;
    const int pair=blockIdx.z%nexp,u=work[2*pair];
    if(u<0 || u>=*ucount) return;
    const int expert=uids[u]; if(expert==384) return;
    const int width=(mat?K2_1:K2_0)[expert];
    const int tile=work[2*pair+1];
    #define RUN(B) routed<B,16>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,k,n,p,sk,wk,maxm,slots,nexp,work,u,expert,tile,mat)
    if(width==4) RUN(2); else if(width==6) RUN(3); else __trap();
    #undef RUN
}
extern "C" __global__ __launch_bounds__(128) void routed32(const half* X0, const half* X1, const int64_t* TP0, const int64_t* TP1,
 const int* K2_0, const int* K2_1, const int* uids, const int* ucount, const int* members,
 float* Z, int k, int n, int p, int sk, int wk, int maxm, int slots, int nexp, const int* work) {
    const int mat=blockIdx.z/nexp;
    const int pair=blockIdx.z%nexp,u=work[2*pair];
    if(u<0 || u>=*ucount) return;
    const int expert=uids[u]; if(expert==384) return;
    const int width=(mat?K2_1:K2_0)[expert];
    const int tile=work[2*pair+1];
    #define RUN(B) routed<B,32>(X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,k,n,p,sk,wk,maxm,slots,nexp,work,u,expert,tile,mat)
    if(width==4) RUN(2); else if(width==6) RUN(3); else __trap();
    #undef RUN
}
extern "C" __global__ void sharedList(const int2* src,int2* dst,const int* ids,const int* count,int n,int shared_n) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n) {
        int2 v=src[j];
        if(v.x>=0 && v.x<*count && ids[v.x]==384 && v.y>=0 && v.y<shared_n) dst[v.y]=v;
    }
}
}
