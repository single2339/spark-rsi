#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CK(call) do {cudaError_t e=(call); if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e));std::exit(2);}} while(0)
__global__ void init(uint32_t* data,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){uint32_t x=i+1;x^=x>>16;x*=0x85ebca6b;x^=x>>13;data[i]=x;}
}
__global__ void calibration_read(const uint32_t* data,uint32_t* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    uint32_t x=0;
    for(;i<n;i+=gridDim.x*blockDim.x) x ^= data[i];
    for(int d=16;d;d>>=1) x^=__shfl_xor_sync(0xffffffff,x,d);
    if(threadIdx.x%32==0) out[(blockIdx.x*blockDim.x+threadIdx.x)/32]=x;
}
int main(){
    constexpr int n=16*1024*1024;
    uint32_t *data,*out;
    CK(cudaMalloc(&data,n*4)); CK(cudaMalloc(&out,256*256/32*4));
    init<<<n/256,256>>>(data,n);CK(cudaDeviceSynchronize());
    calibration_read<<<256,256>>>(data,out,n);CK(cudaDeviceSynchronize());
    uint32_t result[2048],sum=0,reference=0;
    CK(cudaMemcpy(result,out,sizeof(result),cudaMemcpyDeviceToHost));
    for(auto x:result) sum^=x;
    for(uint32_t i=0;i<n;i++){uint32_t x=i+1;x^=x>>16;x*=0x85ebca6b;x^=x>>13;reference^=x;}
    std::printf("logical_bytes=%u checksum=%08x reference=%08x\n",n*4,sum,reference);
    CK(cudaFree(out)); CK(cudaFree(data));
    return sum!=reference;
}
