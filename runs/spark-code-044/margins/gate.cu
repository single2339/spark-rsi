#include <math.h>
extern "C" __global__ void compact_routes(const int* ids,const float* weights,int* picked,float* output,int rows,int keep,int normalize) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=rows) return;
    ids+=row*7; weights+=row*7;
    picked+=row*(keep+1);output+=row*(keep+1);
    int selected[7], n=0, shared=0;
    float total=0.f, kept=0.f;
    for(int s=0;s<7;s++){
        if(ids[s]<0 || ids[s]>384 || !isfinite(weights[s])) asm("trap;");
        if(ids[s]==384) {selected[s]=1;shared++;continue;}
        total+=weights[s];
        int higher=0;
        for(int t=0;t<7;t++) if(ids[t]!=384 && (weights[t]>weights[s] || (weights[t]==weights[s] && t<s))) higher++;
        selected[s]=higher<keep;
        if(selected[s]) kept+=weights[s];
    }
    for(int s=0;s<7;s++) if(selected[s]) {
        picked[n]=ids[s];
        output[n]=ids[s]!=384 && normalize && kept!=0.f ? weights[s]*(total/kept) : weights[s];
        n++;
    }
    if(n!=keep+1 || shared!=1) asm("trap;");
}
