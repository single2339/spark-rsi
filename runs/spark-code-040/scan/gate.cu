#include <cuda_runtime.h>
struct Segment { const uint4* src; unsigned long long words; };
extern "C" __global__ void read_weights(const Segment* segments, unsigned* digest) {
    Segment seg = segments[blockIdx.y];
    uint4 acc = {0, 0, 0, 0};
    for (unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x; i < seg.words; i += gridDim.x * blockDim.x) {
        uint4 v = seg.src[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    unsigned x = acc.x ^ acc.y ^ acc.z ^ acc.w;
    for (unsigned n = 16; n; n >>= 1) x ^= __shfl_xor_sync(0xffffffff, x, n);
    if ((threadIdx.x & 31) == 0)
        digest[(blockIdx.y * gridDim.x + blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32] = x;
}
extern "C" __global__ void fold_segments(const unsigned *hashes, unsigned *out, int lanes) {
    unsigned v=0;
    for (int i=threadIdx.x;i<lanes;i+=32) v ^= hashes[blockIdx.x*lanes+i];
    for (int n=16;n;n/=2) v ^= __shfl_xor_sync(0xffffffff,v,n);
    if (threadIdx.x==0) out[blockIdx.x]=v;
}
