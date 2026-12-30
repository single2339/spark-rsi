#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <algorithm>
struct Descriptor { uint32_t start; uint16_t varying, base; };
static_assert(sizeof(Descriptor)==8);
void ck(cudaError_t rc) { if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc)); }

__global__ void restore(const Descriptor* desc, const uint32_t* planes, uint16_t* dst, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int lane=threadIdx.x%32;
    auto d=desc[i/512];
    unsigned mask=d.varying;
    int active=__popc(mask);
    unsigned v=0;
    if(lane<active) v=planes[d.start + ((i%512)/32)*active+lane];
    unsigned result=d.base;
    int source=0;
    for(int b=0;b<16;b++) {
        if(mask&(1u<<b)) {
            unsigned p=__shfl_sync(0xffffffff,v,source++);
            result|=((p>>lane)&1u)<<b;
        }
    }
    dst[i]=result;
}
__global__ void copy_words(const uint16_t* src,uint16_t* dst,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) dst[i]=src[i];
}
std::vector<char> read(const std::string& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f) throw std::runtime_error(path);
    auto n=f.tellg();f.seekg(0);std::vector<char> b(n); f.read(b.data(),n);
    if(!f) throw std::runtime_error("short file");
    return b;
}
template<class T> T* send(const std::vector<char>& v) {
    T* p; ck(cudaMalloc(&p,std::max<size_t>(1,v.size())));
    if(v.size()) ck(cudaMemcpy(p,v.data(),v.size(),cudaMemcpyHostToDevice)); return p;
}
void sample(const std::string& root,const std::string& label) {
    auto raw=read(root+"/"+label+"-raw.bin"), bits=read(root+"/"+label+"-data.bin"), table=read(root+"/"+label+"-desc.bin");
    int count=raw.size()/2;
    if(!count || count%512 || table.size()!=size_t(count/512)*8) throw std::runtime_error("page mismatch");
    const auto src=send<uint16_t>(raw);
    const auto data=send<uint32_t>(bits);
    const auto desc=send<Descriptor>(table);
    uint16_t* dst; ck(cudaMalloc(&dst,raw.size()));
    int grid=(count+255)/256;
    cudaEvent_t a,b; ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    std::vector<float> observations[2];
    for(int round=0;round<10;round++) {
        for(int pos=0;pos<2;pos++) {
            int mode=(round+pos)%2;
            ck(cudaEventRecord(a));
            for(int j=0;j<12;j++) {
                if(mode) restore<<<grid,256>>>(desc,data,dst,count);
                else copy_words<<<grid,256>>>(src,dst,count);
            }
            ck(cudaGetLastError()); ck(cudaEventRecord(b));ck(cudaEventSynchronize(b));
            float ms;ck(cudaEventElapsedTime(&ms,a,b));
            if(round>=2) observations[mode].push_back(ms/12);
            std::vector<char> actual(raw.size());
            ck(cudaMemcpy(actual.data(),dst,actual.size(),cudaMemcpyDeviceToHost));
            if(actual!=raw) throw std::runtime_error("bitwise verification failed");
            ck(cudaMemset(dst,0xa5,raw.size()));
        }
    }
    printf("{\"kind\":\"%s\",\"raw_bytes\":%zu,\"coded_bytes\":%zu",label.c_str(),raw.size(),bits.size()+table.size());
    for(int mode=0;mode<2;mode++) {
        printf(",\"%s_ms\":[",mode?"restore":"copy");
        for(size_t j=0;j<observations[mode].size();j++) printf("%s%.6f",j?",":"",observations[mode][j]);
        printf("]");
    }
    puts("}"); ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));
    ck(cudaFree(src));ck(cudaFree(data));ck(cudaFree(desc));ck(cudaFree(dst));
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try { sample(argv[1],"tr");sample(argv[1],"scale"); }
    catch(const std::exception& e) { fprintf(stderr,"%s\n",e.what());return 1; }
}
