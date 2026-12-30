// Up to four rows of seven routed slots. Keep expert IDs in ascending order.
        __shared__ unsigned routed_mask;
        if (threadIdx.x < 32) {
            const int lane = threadIdx.x;
            const int id = lane < n ? pick[lane] : -1;
            const bool valid = lane < n && (unsigned)id < (unsigned)E;
            const unsigned mask = __ballot_sync(0xffffffffu, valid);
            const unsigned equal = __match_any_sync(0xffffffffu, id);
            const int pos = __popc(equal & ((1u << lane) - 1));
            const unsigned leaders = __ballot_sync(0xffffffffu, valid && pos == 0);
            int place = 0;
#if TF_BIT_RANK
            unsigned same = leaders, smaller = 0;
#pragma unroll
            for (int bit = 8; bit >= 0; --bit) {
                const bool one = ((unsigned)id >> bit) & 1u;
                const unsigned ones = __ballot_sync(0xffffffffu, one);
                if (one) smaller |= same & ~ones;
                same &= one ? ones : ~ones;
            }
            place = __popc(smaller);
#else
            for (unsigned todo = leaders; todo; todo &= todo - 1) {
                const int other = __shfl_sync(0xffffffffu, id, __ffs(todo) - 1);
                place += other < id;
            }
#endif
            if (valid) {
                if (pos < maxm) members[place * maxm + pos] = lane / slots * 32 + lane % slots;
                if (pos == 0) {
                    uids[place] = id;
                    for (int k = __popc(equal); k < maxm; ++k) members[place * maxm + k] = -1;
                }
            }
            if (lane == 0) {
                *ucount = __popc(leaders);
                routed_mask = mask;
            }
        }
        __syncthreads();
