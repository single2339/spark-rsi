#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#define CHECK(x) do { auto c=(x); if(c!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(c));exit(2);} }while(0)
float fp(unsigned u){float out;std::memcpy(&out,&u,4);return out;}
int main(){
    const float v[]={-INFINITY,-1.0f,-0.0f,0.0f,1.0f,INFINITY,NAN};
    const int w=64640;
    const int batch=24;
    std::vector<float> a(batch*w),b(batch*w);
    std::vector<int2> x(batch),y(batch);
    float *p,*q;int2 *o,*t;
    CHECK(cudaMalloc(&p,a.size()*4));CHECK(cudaMalloc(&q,a.size()*4));
    CHECK(cudaMalloc(&o,batch*sizeof(int2)));CHECK(cudaMalloc(&t,batch*sizeof(int2)));
    int measured=0;
    const int cases=2401+12;
    for(int start=0;start<cases;start+=batch){
        const int n=std::min(batch,cases-start);
        std::fill(a.begin(),a.end(),NAN);std::fill(b.begin(),b.end(),NAN);
        for(int j=0;j<n;j++){
            const int k=start+j;float *aa=a.data()+j*w,*bb=b.data()+j*w;
            if(k<2401){
                aa[0]=v[k%7];aa[w-1]=v[(k/7)%7];bb[0]=v[(k/49)%7];bb[w-1]=v[(k/343)%7];
            }else{
                aa[0]=-INFINITY;aa[17]=fp(0x80000001u);bb[0]=NAN;
                bb[1001]=fp(1u);if(k%2)aa[1024]=fp(2u);
                if(k%3==0)aa[255]=bb[101]=0.0f;
                if(k%4==0)aa[513]=aa[1026]=bb[101]=1.0f;
            }
        }
        CHECK(cudaMemcpy(p,a.data(),n*w*4,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(q,b.data(),n*w*4,cudaMemcpyHostToDevice));
        tf_compact_vocab<<<n,256>>>(p,w,0,o);tf_compact_vocab<<<n,256>>>(q,w,1,t);
        CHECK(cudaGetLastError());CHECK(cudaMemcpy(x.data(),o,n*sizeof(int2),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(y.data(),t,n*sizeof(int2),cudaMemcpyDeviceToHost));
        for(int j=0;j<n;j++){
            float best=a[j*w];int ref=0;
            for(int z=1;z<2*w;z++){float val=z<w?a[j*w+z]:b[j*w+z-w];if(val>best){ref=z;best=val;}}
            auto lhs=x[j],rhs=y[j];
            int id=lhs.y==-2?0:((rhs.y>=0&&(lhs.y<0||unsigned(rhs.x)>unsigned(lhs.x)))?rhs.y:lhs.y);
            if(id!=ref){fprintf(stderr,"argmax mismatch case %d\n",start+j);return 1;}measured++;
        }
    }
    CHECK(cudaFree(t));CHECK(cudaFree(o));CHECK(cudaFree(q));CHECK(cudaFree(p));
    printf("{\"rows\":%d,\"vocab\":%d,\"mismatches\":0}\n",measured,2*w);
}
