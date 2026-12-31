// Split the visible prefix into independent softmax reductions. Follows
// llama.cpp ggml-cuda/fattn-common.cuh, uniform Stream-K fixup (MIT,
// see LICENSE-ggml). The cache stays token-major, with FP32 query, dot,
// softmax and output. Each half warp accumulates eight channels at D=128.
template<U D>
__device__ void partial_step(const float *q,const __half *keys,const __half *values,
                            float *tmp,U heads,U kv_heads,U seen,float scale,U limit) {
    constexpr U W=D/16;
    U part=blockIdx.x/heads, h=blockIdx.x%heads;
    U parts=min(limit,(seen+63)/64);
    if (part>=parts) return;
    U i=threadIdx.x, lane=i%16, group=i/16;
    U start=part*seen/parts, end=(part+1)*seen/parts;
    U offset=h/(heads/kv_heads)*D+lane*2;
    float x[W], y[W]={};
    #pragma unroll
    for (U j=0;j<W;++j) x[j]=q[h*D+lane*2+(j/2)*32+j%2];
    float high=-1.e30f,total=0;
    #pragma unroll 2
    for (U t=start+group;t<end;t+=8) {
        U base=t*kv_heads*D+offset;
        float dot=0;
        #pragma unroll
        for (U j=0;j<W;j+=2) {
            float2 k=__half22float2(*reinterpret_cast<const __half2*>(keys+base+j*16));
            dot=fmaf(x[j],k.x,dot);
            dot=fmaf(x[j+1],k.y,dot);
        }
        #pragma unroll
        for (int d=8;d;d>>=1) dot+=__shfl_xor_sync(0xffffu << (i&16),dot,d,16);
        float score=scale*dot;
        float next=fmaxf(high,score), mul=__expf(high-next), p=__expf(score-next);
        high=next;
        total=fmaf(total,mul,p);
        #pragma unroll
        for (U j=0;j<W;j+=2) {
            float2 v=__half22float2(*reinterpret_cast<const __half2*>(values+base+j*16));
            y[j]=fmaf(p,v.x,mul*y[j]);
            y[j+1]=fmaf(p,v.y,mul*y[j+1]);
        }
    }
    __shared__ float top[8], sum[8], vectors[8][D];
    if (lane==0) { top[group]=high; sum[group]=total; }
    #pragma unroll
    for (U j=0;j<W;++j) vectors[group][lane*2+(j/2)*32+j%2]=y[j];
    __syncthreads();
    if (i>=D) return;
    float peak=top[0], numerator=0, denominator=0;
    #pragma unroll
    for (U j=1;j<8;++j) peak=fmaxf(peak,top[j]);
    #pragma unroll
    for (U j=0;j<8;++j) {
        float w=__expf(top[j]-peak);
        numerator=fmaf(w,vectors[j][i],numerator);
        denominator=fmaf(w,sum[j],denominator);
    }
    U slot=h*limit+part;
    tmp[slot*D+i]=numerator;
    if (i==0) {
        tmp[heads*limit*D+slot*2]=peak;
        tmp[heads*limit*D+slot*2+1]=denominator;
    }
}

extern "C" __global__ void join_step(const float *tmp,float *out,U heads,U dim,
                                    U seen,const U *cursor,U limit) {
    if (cursor) seen=cursor[0]+1;
    U parts=min(limit,(seen+63)/64);
    U h=blockIdx.x, i=threadIdx.x;
    const float *meta=tmp+heads*limit*dim+2*h*limit;
    __shared__ float weights[128], sums[4], maximum[4];
    float high=i<parts?meta[2*i]:-1.e30f;
    float top=high;
    #pragma unroll
    for (int d=16;d;d>>=1) top=fmaxf(top,__shfl_xor_sync(mask,top,d));
    if (!(i%32)) maximum[i/32]=top;
    __syncthreads();
    top=fmaxf(fmaxf(maximum[0],maximum[1]),fmaxf(maximum[2],maximum[3]));
    float factor=__expf(high-top);
    weights[i]=factor;
    float total=i<parts ? factor*meta[2*i+1] : 0;
    #pragma unroll
    for (int d=16;d;d>>=1) total+=__shfl_xor_sync(mask,total,d);
    if (!(i%32)) sums[i/32]=total;
    __syncthreads();
    if (i>=dim) return;
    float num=0;
    #pragma unroll 4
    for (U j=0;j<parts;++j)
        num=fmaf(weights[j],tmp[(h*limit+j)*dim+i],num);
    out[h*dim+i]=num/((sums[0]+sums[1])+(sums[2]+sums[3]));
}
#include "shared_kv.cuh"

// The graph's cursor changes between launches. The fixed grid covers
// both branches, with inactive partitions returning before any loads.
extern "C" __global__ void partial64(const float *q, const __half *k, const __half *v,
        float *tmp, U heads, U banks, U seen, const U *cursor, float scale, U limit) {
    if (cursor) seen=cursor[0]+1;
    if (heads==4*banks && seen>=1024)
        grouped_part<64,4>(q,k,v,tmp,heads,banks,seen,scale,limit);
    else partial_step<64>(q,k,v,tmp,heads,banks,seen,scale,limit);
}

extern "C" __global__ void partial128(const float *q, const __half *k, const __half *v,
        float *tmp, U heads, U banks, U seen, const U *cursor, float scale, U limit) {
    if (cursor) seen=cursor[0]+1;
    if (heads==4*banks && seen>=65)
        grouped_part<128,2>(q,k,v,tmp,heads,banks,seen,scale,limit);
    else partial_step<128>(q,k,v,tmp,heads,banks,seen,scale,limit);
}

