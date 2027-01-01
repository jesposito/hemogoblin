// Dense gated attention with row-major cache storage. F32 storage reuses the
// probability arena for interleaved pairs of half values during prefill.
// Half storage is read in place.
#include <cuda_fp16.h>
using U = unsigned;
static constexpr U mask = 0xffffffffu;

static __device__ __forceinline__ U pack(float a, float b) {
    return __half_as_ushort(__float2half(a)) | (U(__half_as_ushort(__float2half(b))) << 16);
}

static __device__ __forceinline__ void fp_mma(float *v, U a, U b, U c, U d, U x, U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
}

#include "prompt_flash.cuh"

extern "C" __global__ void dense_pack(const float4 *k, const float4 *v, uint2 *out, U count) {
    const U i = blockIdx.x * 128 + threadIdx.x;
    if (i >= count) return;
    const float4 a = k[i], b = v[i];
    out[i] = make_uint2(pack(a.x, a.y), pack(a.z, a.w));
    out[count+i] = make_uint2(pack(b.x, b.y), pack(b.z, b.w));
}

// A block reuses each panel for four heads, or two heads and twice
// as many query positions when the query-to-KV ratio is six.
#define PANEL(H,T) \
extern "C" __global__ void dense_##H##_##T(const float *q, const __half *kv, float *out, \
        U heads, U banks, U seen, U batch) { \
    prompt_flash::run<256,T,H>(q, kv, kv + seen*banks*256, out, heads, banks, seen, batch, 0.0625f); \
}
PANEL(4,16)
PANEL(2,16)
PANEL(4,32)
PANEL(2,32)

#define HISTORY(H,T) \
extern "C" __global__ void half_##H##_##T(const float *q, const __half *keys, const __half *values, \
        float *out, U heads, U banks, U seen, U batch) { \
    prompt_flash::run<256,T,H>(q, keys, values, out, heads, banks, seen, batch, 0.0625f); \
}
HISTORY(4,16)
HISTORY(2,16)

extern "C" __global__ void dense_gate(const float *gates, float *out) {
    const U i = blockIdx.x * 128 + threadIdx.x;
    out[i] /= 1.0f + expf(-gates[(2*(i/256)+1)*256+i%256]);
}

// Follow the uniform Stream-K reduction in llama.cpp fattn-common.cuh
// (MIT, see eng-gpu/kernels/LICENSE-ggml). Each half warp processes a
// disjoint set of rows. Fold eight softmax states into one per block.
extern "C" __global__ void dense_part(const float *q, const float *keys,
        const float *values, float *tmp, U heads, U banks, U seen, U parts) {
    const U h=blockIdx.x%heads, part=blockIdx.x/heads;
    const U i=threadIdx.x, lane=i%16, group=i/16;
    const U start=part*seen/parts, end=(part+1)*seen/parts;
    const U off=h/(heads/banks)*256+lane*2;
    float2 query[8], accum[8]={};
    #pragma unroll
    for (U j=0;j<8;++j) query[j]=*reinterpret_cast<const float2 *>(q+h*256+lane*2+j*32);
    float high=-1.e30f, total=0;
    for (U t=start+group;t<end;t+=8) {
        const U base=t*banks*256+off;
        float dot=0;
        #pragma unroll
        for (U j=0;j<8;++j) {
            const float2 k=*reinterpret_cast<const float2 *>(keys+base+j*32);
            dot=fmaf(query[j].x,k.x,dot);
            dot=fmaf(query[j].y,k.y,dot);
        }
        #pragma unroll
        for (int d=8;d;d>>=1) dot+=__shfl_xor_sync(0xffffu<<(i&16),dot,d,16);
        const float score=0.0625f*dot;
        const float next=fmaxf(high,score), f=__expf(high-next), p=__expf(score-next);
        high=next;
        total=fmaf(total,f,p);
        #pragma unroll
        for (U j=0;j<8;++j) {
            const float2 v=*reinterpret_cast<const float2 *>(values+base+j*32);
            accum[j].x=fmaf(p,v.x,f*accum[j].x);
            accum[j].y=fmaf(p,v.y,f*accum[j].y);
        }
    }
    __shared__ float top[8], sum[8], vectors[8][256];
    if (!lane) { top[group]=high; sum[group]=total; }
    #pragma unroll
    for (U j=0;j<8;++j) {
        vectors[group][lane*2+j*32]=accum[j].x;
        vectors[group][lane*2+j*32+1]=accum[j].y;
    }
    __syncthreads();
    float peak=top[0], a=0, b=0, den=0;
    #pragma unroll
    for (U j=1;j<8;++j) peak=fmaxf(peak,top[j]);
    #pragma unroll
    for (U j=0;j<8;++j) {
        float w=__expf(top[j]-peak);
        a=fmaf(w,vectors[j][i],a);
        b=fmaf(w,vectors[j][i+128],b);
        den=fmaf(w,sum[j],den);
    }
    const U slot=h*parts+part;
    tmp[slot*256+i]=a;
    tmp[slot*256+i+128]=b;
    if (!i) {
        tmp[heads*parts*256+slot*2]=peak;
        tmp[heads*parts*256+slot*2+1]=den;
    }
}

#include "shared_kv.cuh"

extern "C" __global__ void dense_pair(const float *q, const float *keys,
        const float *values, float *tmp, U heads, U banks, U seen, U parts) {
    grouped_part<256,2>(q,keys,values,tmp,heads,banks,seen,0.0625f,parts);
}

extern "C" __global__ void half_pair(const float *q, const __half *keys,
        const __half *values, float *tmp, U heads, U banks, U seen, U parts) {
    grouped_part<256,2>(q,keys,values,tmp,heads,banks,seen,0.0625f,parts);
}

// One four-warp block per head. Each lane writes both halves after the
// global denominator is known. Apply the query gate exactly once.
static __device__ __forceinline__ void join_parts(const float *tmp, const float *gates,
        float *out, U heads, U parts) {
    const U h=blockIdx.x, i=threadIdx.x;
    const float *meta=tmp+heads*parts*256+2*h*parts;
    __shared__ float weights[128], sums[4], maximum[4];
    float high=i<parts ? meta[2*i] : -1.e30f;
    float top=high;
    #pragma unroll
    for (int d=16;d;d>>=1) top=fmaxf(top,__shfl_xor_sync(mask,top,d));
    if (!(i%32)) maximum[i/32]=top;
    __syncthreads();
    top=fmaxf(fmaxf(maximum[0],maximum[1]),fmaxf(maximum[2],maximum[3]));
    const float factor=__expf(high-top);
    weights[i]=factor;
    float total=i<parts ? factor*meta[2*i+1] : 0;
    #pragma unroll
    for (int d=16;d;d>>=1) total+=__shfl_xor_sync(mask,total,d);
    if (!(i%32)) sums[i/32]=total;
    __syncthreads();
    float a=0,b=0;
    #pragma unroll 4
    for (U j=0;j<parts;++j) {
        a=fmaf(weights[j],tmp[(h*parts+j)*256+i],a);
        b=fmaf(weights[j],tmp[(h*parts+j)*256+i+128],b);
    }
    const float den=(sums[0]+sums[1])+(sums[2]+sums[3]);
    const float *gate=gates+(2*h+1)*256+i;
    out[h*256+i]=a/den/(1.f+expf(-gate[0]));
    out[h*256+i+128]=b/den/(1.f+expf(-gate[128]));
}

extern "C" __global__ void dense_join(const float *tmp, const float *gates,
        float *out, U heads, U parts) {
    join_parts(tmp, gates, out, heads, parts);
}

// The grid is sized for the largest prefix. The partials and their
// metadata use the active stride, just as in the eager pair and join.
static __device__ __forceinline__ U step_parts(U pos, U limit) {
    return min(limit, pos/64 + 1);
}

extern "C" __global__ void dense_step_pair(const float *q, const float *keys,
        const float *values, float *tmp, U heads, U banks, const U *cursor, U capacity, U limit) {
    const U pos = *cursor;
    if (pos >= capacity) return;
    grouped_part<256,2>(q, keys, values, tmp, heads, banks, pos+1, 0.0625f, step_parts(pos,limit));
}

extern "C" __global__ void half_step_pair(const float *q, const __half *keys,
        const __half *values, float *tmp, U heads, U banks, const U *cursor, U capacity, U limit) {
    const U pos = *cursor;
    if (pos >= capacity) return;
    grouped_part<256,2>(q, keys, values, tmp, heads, banks, pos+1, 0.0625f, step_parts(pos,limit));
}

extern "C" __global__ void dense_step_join(const float *tmp, const float *gates,
        float *out, U heads, const U *cursor, U capacity, U limit) {
    const U pos = *cursor;
    if (pos >= capacity) return;
    join_parts(tmp, gates, out, heads, step_parts(pos,limit));
}
