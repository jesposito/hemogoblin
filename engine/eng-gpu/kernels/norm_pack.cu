// Adapted from llama.cpp 050ee92d04c2, MIT. See NOTICE and LICENSE-ggml.
#include "packed_vector.cuh"

// Decode one row. The RMS tree matches fast_norm in block.cu. Each warp
// then makes one group of 32 codes, storing the layouts requested by the
// products. Group needs the integer sum times the rounded scale. The
// upstream MMVQ kernel expects block_q8_1 with the unquantized sum.
__device__ __forceinline__ float norm_sum(float x) {
    #pragma unroll
    for (int d=16; d; d/=2) x += __shfl_xor_sync(mask,x,d);
    return x;
}

extern "C" __global__ __launch_bounds__(1024) void norm_pack(
        const float *x, const float *gain, float *y, U k, float eps, Group *out, Byte *q8) {
    __shared__ float sums[32];
    const U t = threadIdx.x, lane = t%32;
    float v = 0;
    for (U i=t; i<k; i+=blockDim.x) v = __fmaf_rn(x[i],x[i],v);
    v = norm_sum(v);
    if (!lane) sums[t/32] = v;
    __syncthreads();
    const float total = norm_sum(lane < blockDim.x/32 ? sums[lane] : 0.f);
    const float scale = rsqrtf(__fadd_rn(__fdiv_rn(total,float(k)),eps));
    for (U i=t; i<k; i+=blockDim.x) {
        const float a = x[i]*scale*gain[i];
        y[i] = a;
        float peak = fabsf(a);
        #pragma unroll
        for (int d=16; d; d/=2) peak = fmaxf(peak,__shfl_xor_sync(mask,peak,d));
        const float delta = peak/127.f;
        const int q = delta == 0 ? 0 : int(roundf(a/delta));
        if (out) {
            Group &g = out[i/32];
            reinterpret_cast<signed char *>(g.q)[lane] = q;
            const int sum = __reduce_add_sync(mask,q);
            if (!lane) {
                g.d = half_round(delta);
                g.sum = g.d*sum;
            }
        }
        if (q8) {
            Byte *b = q8 + (i/32)*36;
            b[4+lane] = peak == 0 ? 0 : Byte(int(roundf(a/delta)));
            const float sum = norm_sum(a);
            if (!lane) *reinterpret_cast<half2 *>(b) = __floats2half2_rn(delta,sum);
        }
    }
}

// One warp per output. The same activation and sum order as routed_mv12 and routed_mv8,
// with independent destinations so K and V go straight into the cache.
template<U kind>
__device__ __forceinline__ void grouped_rows(const Group *x, U k,
        const Byte *a, float *ya, U na, const Byte *b, float *yb, U nb,
        const Byte *c, float *yc, U nc, const Byte *d, float *yd, U nd) {
    U r = index1()/32;
    if (r >= nd) return;
    const Byte *w = r<na ? a : r<nb ? b : r<nc ? c : d;
    float *out = r<na ? ya : r<nb ? yb : r<nc ? yc : yd;
    r -= r<na ? 0 : r<nb ? na : r<nc ? nb : nc;
    const float v = warp_vector<kind>(w,x,r,k);
    if (threadIdx.x%32 == 0) out[r] = v;
}

#define GROUP(NAME, TYPE) \
extern "C" __global__ void NAME(const Group *x, U k, \
        const Byte *a, float *ya, U na, const Byte *b, float *yb, U nb, \
        const Byte *c, float *yc, U nc, const Byte *d, float *yd, U nd) { \
    grouped_rows<TYPE>(x,k,a,ya,na,b,yb,nb,c,yc,nc,d,yd,nd); \
}
GROUP(group_q4, 12)
GROUP(group_q8, 8)
#undef GROUP

// Keep a branch value per iteration until the reduction completes. The
// normalized branch is still visible to callers which record stage output.
// Round the product, residual addition and optional scale separately.
extern "C" __global__ __launch_bounds__(1024) void post_rms(
        float *x, float *branch, const float *gain, U k, float eps, float factor) {
    __shared__ float sums[32];
    const U t = threadIdx.x, lane = t%32;
    float a[8], v = 0.f;
    #pragma unroll
    for (U j=0; j<8; ++j) {
        const U i = t+j*blockDim.x;
        if (i < k) {
            a[j] = branch[i];
            v = __fmaf_rn(a[j],a[j],v);
        }
    }
    v = norm_sum(v);
    if (!lane) sums[t/32] = v;
    __syncthreads();
    const float total = norm_sum(lane < blockDim.x/32 ? sums[lane] : 0.f);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total,float(k)),eps));
    #pragma unroll
    for (U j=0; j<8; ++j) {
        const U i = t+j*blockDim.x;
        if (i < k) {
            const float b = __fmul_rn(__fmul_rn(a[j],inv),gain[i]);
            branch[i] = b;
            x[i] = __fmul_rn(__fadd_rn(x[i],b),factor);
        }
    }
}
// One fixed 2816-wide row. Preserve the 512-thread FMA and shuffle tree
// and both roundings of the gain product. Read all operands up front.
template<int Op>
__device__ __forceinline__ void row2816(const float *x, const float *g, float *out, float eps,
                                        const float *extra, float *other, float factor, Group *groups) {
    constexpr int paired = Op == 1, post = Op == 2, quant = Op == 3;
    __shared__ float sums[16];
    const U t = threadIdx.x, lane = t%32;
    float a[6], b[6], c[6];
    #pragma unroll
    for (U j=0;j<6;++j) {
        const U i=t+j*512;
        if (i < 2816) {
            a[j]=x[i];
            b[j]=g[i];
            if (paired || post) c[j]=extra[i];
        }
    }
    float v=0;
    #pragma unroll
    for (U j=0;j<6;++j) {
        if (t+j*512 < 2816) v=__fmaf_rn(a[j],a[j],v);
    }
    v=norm_sum(v);
    if (!lane) sums[t/32]=v;
    __syncthreads();
    float total=norm_sum(lane<16 ? sums[lane] : 0.f);
    float scale=rsqrtf(__fadd_rn(__fdiv_rn(total,2816.f),eps));
    #pragma unroll
    for (U j=0;j<6;++j) {
        const U i=t+j*512;
        if (i < 2816) {
            const float r=__fmul_rn(a[j],scale);
            const float y=__fmul_rn(r,b[j]);
            out[i]=y;
            if (paired) other[i]=__fmul_rn(r,c[j]);
            if (post) other[i]=__fmul_rn(__fadd_rn(c[j],y),factor);
            if (quant) {
                float peak=fabsf(y);
                #pragma unroll
                for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(mask,peak,d));
                const float delta=peak/127.f;
                const int code=delta==0 ? 0 : int(roundf(y/delta));
                const int sum=__reduce_add_sync(mask,code);
                Group &block=groups[i/32];
                reinterpret_cast<signed char *>(block.q)[lane]=code;
                if (!lane) {
                    block.d=half_round(delta);
                    block.sum=block.d*sum;
                }
            }
        }
    }
}

extern "C" __global__ void row_one(const float *x,const float *g,float *y,float eps) {
    row2816<0>(x,g,y,eps,nullptr,nullptr,1.f,nullptr);
}
extern "C" __global__ void row_two(const float *x,const float *g,float *y,float eps,const float *g2,float *y2) {
    row2816<1>(x,g,y,eps,g2,y2,1.f,nullptr);
}
extern "C" __global__ void row_post(float *x,float *branch,const float *g,float eps,float factor) {
    row2816<2>(branch,g,branch,eps,x,x,factor,nullptr);
}
extern "C" __global__ void row_pack(const float *x,const float *g,float *y,float eps,Group *groups) {
    row2816<3>(x,g,y,eps,nullptr,nullptr,1.f,groups);
}

extern "C" __global__ void router2816(const float *__restrict__ w,const float *__restrict__ x,float *y) {
    const U r=blockIdx.x;
    const U i=threadIdx.x;
    float s=0;
    #pragma unroll
    for(U j=0;j<88;++j) {
        U c=i+j*32;
        s=__fmaf_rn(w[r*2816+c],x[c],s);
    }
    s=finish_dot(s);
    if (!i) y[r]=s;
}

// Add a branch to the residual, normalize the sum and store its MMVQ codes.
// Each stage rounds as combine, rms_fast1024 and pack_mv do. add may be null.
extern "C" __global__ __launch_bounds__(1024) void add_norm_pack(
        float *x, const float *add, const float *gain, float *y, U k, float eps, Byte *q8) {
    __shared__ float sums[32];
    const U t = threadIdx.x, lane = t%32;
    float a[8], v = 0.f;
    #pragma unroll
    for (U j=0; j<8; ++j) {
        const U i = t+j*blockDim.x;
        if (i < k) {
            a[j] = x[i];
            if (add) {
                a[j] = __fadd_rn(a[j],add[i]);
                x[i] = a[j];
            }
            v = __fmaf_rn(a[j],a[j],v);
        }
    }
    v = norm_sum(v);
    if (!lane) sums[t/32] = v;
    __syncthreads();
    const float total = norm_sum(lane < blockDim.x/32 ? sums[lane] : 0.f);
    const float scale = rsqrtf(__fadd_rn(__fdiv_rn(total,float(k)),eps));
    #pragma unroll
    for (U j=0; j<8; ++j) {
        const U i = t+j*blockDim.x;
        // k is a multiple of 256, so a warp agrees on this branch.
        if (i < k) {
            const float b = __fmul_rn(__fmul_rn(a[j],scale),gain[i]);
            y[i] = b;
            float peak = fabsf(b);
            #pragma unroll
            for (int d=16; d; d/=2) peak = fmaxf(peak,__shfl_xor_sync(mask,peak,d));
            const float delta = peak/127.f;
            Byte *block = q8 + (i/32)*36;
            block[4+lane] = peak == 0 ? 0 : Byte(int(roundf(b/delta)));
            const float sum = norm_sum(b);
            if (!lane) *reinterpret_cast<half2 *>(block) = __floats2half2_rn(delta,sum);
        }
    }
}
