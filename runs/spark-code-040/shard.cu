// Each row retains the first largest ID. A NaN at global token zero overrides both shards.
extern "C" __global__ void tf_compact_vocab(const float *input, int width, int rank, int2 *output) {
    __shared__ unsigned keys[256];
    __shared__ int ids[256];
    const int tid = threadIdx.x;
    const float *row = input + static_cast<size_t>(blockIdx.x) * width;
    unsigned best = 0;
    int id = -1;
    for (int i=tid; i<width; i+=blockDim.x) {
        unsigned bits = __float_as_uint(row[i]);
        unsigned magnitude = bits & 0x7fffffffu;
        if (magnitude > 0x7f800000u) continue;
        if (magnitude == 0) bits = 0;
        unsigned key = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
        if (id < 0 || key > best) { best=key; id=i; }
    }
    keys[tid]=best; ids[tid]=id;
    __syncthreads();
    for (int step=128; step; step/=2) {
        if (tid<step && ids[tid+step]>=0 &&
            (ids[tid]<0 || keys[tid+step]>keys[tid] ||
             (keys[tid+step]==keys[tid] && ids[tid+step]<ids[tid]))) {
            keys[tid]=keys[tid+step]; ids[tid]=ids[tid+step];
        }
        __syncthreads();
    }
    if (tid==0) {
        int winner=ids[0];
        if (rank==0 && (__float_as_uint(row[0]) & 0x7fffffffu)>0x7f800000u) winner=-2;
        output[blockIdx.x]=make_int2(static_cast<int>(keys[0]),winner<0 ? winner : rank*width+winner);
    }
}
