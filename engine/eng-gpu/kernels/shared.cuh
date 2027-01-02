// vector_rows with a warp for one row and up to T tokens, so the row's weights are unpacked once.
// Every token keeps vector_dot's groups, order of sums and shuffle tree, and so its bits.
template<U Kind, U Bytes, U T>
__device__ __forceinline__ void shared_rows(const Byte *__restrict__ w, const float4 *__restrict__ x, float *__restrict__ y,
                                            U rows, U k, U batch) {
    const U warp = index1()/32, lane = threadIdx.x%32;
    const U row = warp%rows, first = warp/rows*T, blocks = k/256;
    if (first >= batch) return;
    const Byte *base = w + row*static_cast<unsigned long long>(blocks)*Bytes;
    // A token past the end reads the last one's input and stores nothing.
    const float4 *in[T];
    float sum[T];
    #pragma unroll
    for (U t=0; t<T; ++t) { in[t] = x + (first+t<batch ? first+t : batch-1)*static_cast<unsigned long long>(k/4); sum[t] = 0; }
    #pragma unroll 1
    for (U i=lane/16; i<blocks; i+=2) {
        const Byte *b = base + i*static_cast<unsigned long long>(Bytes);
        if (Kind==12) {
            #pragma unroll
            for (U t=0; t<T; ++t) sum[t] = q4_part(b, in[t]+64*i, lane, sum[t]);
        } else {
            #pragma unroll
            for (U n=0; n<4; ++n) {
                const U g=2*n+(lane/8)%2, j=lane%8;
                #pragma unroll
                for (U t=0; t<T; ++t) sum[t] += group_dot<Kind>(b, g, j, in[t][i*64+8*g+j]);
            }
        }
    }
    #pragma unroll
    for (int shift=16; shift; shift>>=1) {
        #pragma unroll
        for (U t=0; t<T; ++t) sum[t] += __shfl_down_sync(mask, sum[t], shift);
    }
    if (lane!=0) return;
    #pragma unroll
    for (U t=0; t<T; ++t) if (first+t<batch) y[(first+t)*static_cast<unsigned long long>(rows)+row] = sum[t];
}

template<U T>
__device__ __forceinline__ void shared_kind(const Byte *w, const float4 *x, float *y, U rows, U k, U batch, U kind) {
    switch (kind) {
        case 2: return shared_rows<2,144,T>(w,x,y,rows,k,batch);
        case 6: return shared_rows<6,176,T>(w,x,y,rows,k,batch);
        case 8: return shared_rows<8,272,T>(w,x,y,rows,k,batch);
        case 12: return shared_rows<12,144,T>(w,x,y,rows,k,batch);
        case 13: return shared_rows<13,176,T>(w,x,y,rows,k,batch);
        case 14: return shared_rows<14,210,T>(w,x,y,rows,k,batch);
        case 16: return shared_rows<16,66,T>(w,x,y,rows,k,batch);
        case 17: return shared_rows<17,74,T>(w,x,y,rows,k,batch);
        case 18: return shared_rows<18,98,T>(w,x,y,rows,k,batch);
        case 21: return shared_rows<21,110,T>(w,x,y,rows,k,batch);
        case 22: return shared_rows<22,82,T>(w,x,y,rows,k,batch);
        case 23: return shared_rows<23,136,T>(w,x,y,rows,k,batch);
        case 30: return shared_rows<30,512,T>(w,x,y,rows,k,batch);
    }
}

#define ROWS(T) extern "C" __global__ void vector_rows_##T(const Byte *w, const float4 *x, float *y, U rows, U k, U batch, U kind) { shared_kind<T>(w,x,y,rows,k,batch,kind); }
ROWS(2)
ROWS(3)
ROWS(4)
#undef ROWS
// BF16 weights are the largest to read and need no unpacking, so eight tokens share them.
extern "C" __global__ void vector_rows_8(const Byte *w, const float4 *x, float *y, U rows, U k, U batch, U kind) {
    if (kind == 30) shared_rows<30,512,8>(w,x,y,rows,k,batch);
}
