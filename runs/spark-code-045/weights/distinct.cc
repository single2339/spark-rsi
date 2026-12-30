#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <unistd.h>
#include <vector>

// Count distinct fingerprints. Collisions only decrease this count; it is a lower bound on distinct byte strings.
using U=uint64_t;
static U mix(U v) {
    v^=v>>30; v*=0xbf58476d1ce4e5b9ULL;
    v^=v>>27; v*=0x94d049bb133111ebULL; return v^(v>>31);
}
static U hash16(U a,U b) {
    return mix(a*0xa24baed4963ee407ULL+std::rotl(b*0x9fb21c651e98df25ULL,31)+0xcbe31ac250357245ULL);
}
struct Bits {
    std::vector<U> words;
    U mask;
    explicit Bits(unsigned power):words((U{1}<<power)/64),mask((U{1}<<power)-1){}
    void add(U hash) {
        U index=hash&mask;words[index>>6]|=U{1}<<(index&63);
    }
    void prefetch(U hash) {__builtin_prefetch(&words[(hash&mask)>>6],1,1);}
    U count() const {
        U n=0;for(U x:words)n+=std::popcount(x);return n;
    }
    void clear(){std::fill(words.begin(),words.end(),0);}
};
template<size_t N> struct KeyHash {
    size_t operator()(const std::array<U,N>& key) const {
        if constexpr(N==2)return hash16(key[0],key[1]);
        else return mix(hash16(key[0],key[1])^std::rotl(hash16(key[2],key[3]),23));
    }
};
template<size_t N> struct Fingerprints {
    Bits global,layer;
    std::unordered_set<std::array<U,N>,KeyHash<N>> exact_sample[4];
    U occurrences[4]={};
    Fingerprints(unsigned bits,unsigned layer_bits):global(bits),layer(layer_bits){}
    void take(const unsigned char *bytes,U h){
        global.add(h); layer.add(h);
        // Select by content, identically across all experts and layers. Always retain full bytes for equality.
        if((h>>50)<4){
            auto bucket=h>>50;
            std::array<U,N> key;std::memcpy(key.data(),bytes,8*N);
            occurrences[bucket]++;exact_sample[bucket].insert(key);
        }
    }
    void print_sample(){
        std::cout<<"[";
        for(unsigned j=0;j<4;j++){if(j)std::cout<<",";std::cout<<"["<<occurrences[j]<<","<<exact_sample[j].size()<<"]";}
        std::cout<<"]";
    }
};
struct Hashes{U a,b,c;};
int main(int argc,char**argv){
    if(argc!=2 && argc!=3)return 2;
    const bool fixture=argc==3;
    Fingerprints<2> small(fixture?15:33,fixture?12:30);
    Fingerprints<4> large(fixture?15:32,fixture?12:30);
    std::ifstream spans(argv[1]);std::string path;std::getline(spans,path);
    int fd=open(path.c_str(),O_RDONLY|O_DIRECT);
    if(fd<0){perror("open O_DIRECT");return 1;}
    constexpr size_t chunk=4*1024*1024, align=4096;
    void* mem=nullptr;if(posix_memalign(&mem,align,chunk+align))return 1;
    auto* buf=static_cast<unsigned char*>(mem);
    int prev=-1,li;U start,len,layer_bytes=0,total=0;
    auto finish_layer=[&]{
        if(prev<0)return;
        std::cout<<"{\"layer\":"<<prev<<",\"bytes\":"<<layer_bytes<<",\"fp16\":"<<small.layer.count()<<",\"fp32\":"<<large.layer.count()<<"}"<<std::endl;
        small.layer.clear();large.layer.clear();layer_bytes=0;
    };
    while(spans>>li>>start>>len){
        if(li!=prev){finish_layer();if(li<=prev)return 3;prev=li;}
        if(!len || len%32)return 4;
        layer_bytes+=len;total+=len;
        while(len){
            const U mis=start%align,n=std::min<U>(len,chunk);
            const U want=(mis+n+align-1)/align*align;
            auto got=pread(fd,buf,want,start-mis);
            if(got<0 || U(got)<mis+n){perror("read");return 1;}
            for(U off=0;off<n;){
                Hashes hashes[128];U count=std::min<U>(128,(n-off)/32);
                const unsigned char* block=buf+mis+off;
                for(U j=0;j<count;j++){
                    U v[4];std::memcpy(v,block+32*j,32);
                    auto &z=hashes[j];z.a=hash16(v[0],v[1]);z.b=hash16(v[2],v[3]);z.c=mix(z.a^std::rotl(z.b,23));
                    small.global.prefetch(z.a);small.global.prefetch(z.b);small.layer.prefetch(z.a);small.layer.prefetch(z.b);
                    large.global.prefetch(z.c);large.layer.prefetch(z.c);
                }
                for(U j=0;j<count;j++){
                    auto z=hashes[j];auto p=block+32*j;small.take(p,z.a);small.take(p+16,z.b);large.take(p,z.c);
                }
                off+=count*32;
            }
            start+=n;len-=n;
        }
    }
    finish_layer();close(fd);free(mem);
    std::cout<<"{\"total_bytes\":"<<total<<",\"global_fp16\":"<<small.global.count()<<",\"global_fp32\":"<<large.global.count()<<",\"sample16\":";
    small.print_sample();std::cout<<",\"sample32\":";large.print_sample();std::cout<<"}"<<std::endl;
    return 0;
}
