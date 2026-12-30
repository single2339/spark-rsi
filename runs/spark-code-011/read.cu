#include <cuda_runtime.h>
extern "C" __global__ void fill_noise(unsigned *data, unsigned words) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for(;i<words;i+=gridDim.x*blockDim.x){unsigned x=i+1;x^=x>>16;x*=0x85ebca6b;x^=x>>13;data[i]=x;}
}
extern "C" __global__ void sweep_cache(const unsigned *data,unsigned *sink,unsigned words){
    unsigned acc=0;
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<words;i+=gridDim.x*blockDim.x) acc^=data[i];
    for(int n=16;n;n>>=1) acc^=__shfl_xor_sync(0xffffffff,acc,n);
    if((threadIdx.x&31)==0)sink[(blockIdx.x*blockDim.x+threadIdx.x)/32]=acc;
}
