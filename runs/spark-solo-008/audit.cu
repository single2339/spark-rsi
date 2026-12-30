#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include "reference.cuh"
#include "candidate.cuh"

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) { fprintf(stderr,"%s\n",cudaGetErrorString(rc)); exit(2); }
}
template<class T> T* allocate(size_t count) {
    T* p; check(cudaMallocManaged(&p, sizeof(T)*count)); return p;
}
int main() {
    constexpr int K=5120, E=385, S=7, P=28;
    auto picks=allocate<int>(P);
    auto x=allocate<__nv_bfloat16>(4*K);
    auto g=allocate<half>(E*K), u=allocate<half>(E*K);
    auto w=allocate<float>(P), y=allocate<float>(P*K);
    for(int j=0;j<4*K;++j) x[j]=__float2bfloat16((j%31-15)*0.015625f);
    for(int j=0;j<E*K;++j) { g[j]=__float2half((j%5-2)*0.5f); u[j]=__float2half((j%7-3)*0.25f); }
    for(int j=0;j<P*K;++j) y[j]=(j%13-6)*0.125f;
    for(int j=0;j<P;++j) w[j]=0.25f*(j%4);
    struct Buffers { int* ids,*count,*members,*epoch; half *xg,*xu; float* out; } buf[2];
    for(auto& b:buf) b={allocate<int>(P),allocate<int>(1),allocate<int>(P*4),allocate<int>(1),allocate<half>(P*K),allocate<half>(P*K),allocate<float>(4*K)};
    int cases=0;
    for(int rows=1;rows<=4;++rows) for(int scenario=0;scenario<12;++scenario) {
        int n=rows*S;
        for(int i=0;i<n;++i) {
            int id=(i*131+scenario*181)%E;
            if(scenario==0) id=-1;
            if(scenario==1) id=385;
            if(scenario==2) id=384-i%S;
            if(scenario==3) id=i%S==0?384:((i*73)%383);
            if(scenario==4 && i/S==1) id=-1;
            if(scenario>=5 && i%scenario==0) id=4096;
            picks[i]=id;
        }
        for(int which=0;which<2;++which) {
            auto& b=buf[which]; *b.epoch=7; *b.count=-1;
            std::fill_n(b.ids,P,-9); std::fill_n(b.members,P*4,-9);
            memset(b.xg,0x53,P*K*2);memset(b.xu,0x53,P*K*2);memset(b.out,0x53,4*K*4);
            int grid=1+(n*(K/128)*2+7)/8;
#define LAUNCH_ARGS x,K,picks,g,u,b.xg,b.xu,K,S,E,rows,b.ids,b.count,b.members,rows,w,y,nullptr,b.out,K,1,b.epoch
            if(which==0) tf_reference::decode_prep_kernel<__nv_bfloat16><<<grid,256,2*n*4>>>(LAUNCH_ARGS);
            else tf_small_prep::tf_small_prep_kernel<<<grid,256,2*n*4>>>(LAUNCH_ARGS);
            check(cudaGetLastError());check(cudaDeviceSynchronize());
        }
        auto& a=buf[0];auto& b=buf[1];
        if(*a.count!=*b.count || *a.epoch!=8 || *b.epoch!=8 || memcmp(a.ids,b.ids,P*4) ||
           memcmp(a.members,b.members,P*4*4) || memcmp(a.xg,b.xg,P*K*2) ||
           memcmp(a.xu,b.xu,P*K*2) || memcmp(a.out,b.out,4*K*4)) {
            fprintf(stderr,"mismatch, rows=%d case=%d\n",rows,scenario);return 3;
        }
        ++cases;
    }
    printf("{\"cases\":%d,\"equal\":true}\n",cases);
}
