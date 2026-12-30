#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#define CHECK(op) do {auto err=(op); if(err!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#op,cudaGetErrorString(err));std::exit(2);}}while(0)
__host__ __device__ uint32_t mix(uint32_t i) {
    uint32_t x=i+1; x^=x>>16; x*=0x85ebca6b; return x^(x>>13);
}
__global__ void init(uint32_t* data, int n) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) data[i]=mix(i);
}
__global__ void read_all(const uint4* data, uint32_t* out, int n) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    uint4 v={0,0,0,0};
    for(int i=tid;i<n;i+=gridDim.x*blockDim.x){
        uint4 a=data[i]; v.x^=a.x; v.y^=a.y; v.z^=a.z; v.w^=a.w;
    }
    uint32_t x=v.x^v.y^v.z^v.w;
    for(int d=16;d>0;d/=2) x^=__shfl_xor_sync(0xffffffff,x,d);
    if(tid%32==0) out[tid/32]=x;
}
int main(){
    constexpr int words=1<<27;
    cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop,0));
    int blocks=prop.multiProcessorCount*24, threads=256, warps=blocks*threads/32;
    uint32_t *data,*out;
    CHECK(cudaMalloc(&data,words*4)); CHECK(cudaMalloc(&out,warps*4));
    init<<<blocks,threads>>>(data,words);
    for(int i=0;i<4;i++) read_all<<<blocks,threads>>>((uint4*)data,out,words/4);
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a,b;CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));
    std::printf("{\"logical_bytes\":%d,\"l2_bytes\":%d,\"ms\":[",words*4,prop.l2CacheSize);
    for(int rep=0;rep<11;rep++){
        CHECK(cudaEventRecord(a));
        read_all<<<blocks,threads>>>((uint4*)data,out,words/4);
        CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));
        float ms;CHECK(cudaEventElapsedTime(&ms,a,b));
        std::printf("%s%.6f",rep?",":"",ms);
    }
    std::vector<uint32_t> host(warps), ref(warps,0);
    CHECK(cudaMemcpy(host.data(),out,warps*4,cudaMemcpyDeviceToHost));
    for(int i=0;i<words;i++) ref[(i/128)%warps]^=mix(i);
    int wrong=0;for(int i=0;i<warps;i++) wrong+=(host[i]!=ref[i]);
    std::printf("],\"verified_warps\":%d,\"different\":%d}\n",warps,wrong);
    CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));CHECK(cudaFree(data));CHECK(cudaFree(out));
    return wrong!=0;
}
