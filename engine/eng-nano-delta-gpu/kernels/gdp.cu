#include "common.cuh"

// Each head has one Q and three pairs of K and V. Their GGUF indices
// run over all heads before moving on to the next correction.
__device__ inline float warp_sum(float x) {
    #pragma unroll
    for (U j = 16; j; j >>= 1) x += __shfl_down_sync(mask, x, j);
    return __shfl_sync(mask, x, 0);
}

template<int D, int V, bool verify>
__device__ __forceinline__ void advance(
    const float *q, const float *k, const float *v, const float *z,
    const float *alpha, const float *beta, U sq, U sk, U sv, U sz, U sa, U sb,
    const float *params, float *state, float *out, float eps, U flags, U batch,
    float *trace, float *saved, U stride) {
    const U h = blockIdx.x, heads = gridDim.x, i = threadIdx.x;
    const U warp = i/32, lane = i%32, x = lane%8;
    const U channels = heads*(4*D+3*V);
    const float *a = params + 4*channels;
    const float *dt = a+heads, *norm = dt+heads;
    float *matrix = state + 3*channels + h*V*D;
    __shared__ float conv[4*D+3*V], gated[V], keep, gain[3], inv;
    for (U t = 0; t < batch; ++t) {
        const bool reset = (flags & 1) && t == 0;
        float *mark = verify ? saved + t*stride : nullptr;
        if (i == 0) {
            float g = alpha[t*sa+h]+dt[h];
            float soft = g > 20.f ? g : g < -20.f ? expf(g) : log1pf(expf(g));
            keep = expf(a[h]*soft);
        }
        if (i < 3) gain[i] = sigmoid(beta[t*sb+i*heads+h]);
        for (U j = i; j < 4*D+3*V; j += 128) {
            U channel;
            float input;
            if (j < D) {
                channel = h*D+j;
                input = q[t*sq+channel];
            } else if (j < 4*D) {
                U at = (((j-D)/D)*heads+h)*D + j%D;
                channel = heads*D+at;
                input = k[t*sk+at];
            } else {
                U at = (((j-4*D)/V)*heads+h)*V + (j-4*D)%V;
                channel = 4*heads*D+at;
                input = v[t*sv+at];
            }
            Channel filter;
            filter.load(state+3*channel, 1, params+4*channel, reset);
            if (verify) filter.save(mark+3*channel, 1);
            conv[j] = filter.next(input);
            filter.save(state+3*channel, 1);
            if (flags & 2) trace[channel] = conv[j];
        }
        __syncthreads();
        // One warp normalizes Q, the other three normalize the three K vectors.
        float *vec = conv+warp*D;
        float squares = 0.f;
        #pragma unroll
        for (U j = lane; j < D; j += 32) squares += vec[j]*vec[j];
        const float scale = warp ? 1.f : 1.f/sqrtf(float(D));
        const float unit = scale/sqrtf(warp_sum(squares)+1.e-6f);
        #pragma unroll
        for (U j = lane; j < D; j += 32) vec[j] *= unit;
        __syncthreads();

        // Retain one rectangular state row in eight lanes across all three
        // corrections. Each subsequent prediction sees the corrected row.
        #pragma unroll 1
        for (U r = i/8; r < V; r += 16) {
            float row[D/8];
            #pragma unroll
            for (U j = 0; j < D/8; ++j) {
                U at = r*D+8*j+x;
                float old = reset ? 0.f : matrix[at];
                if (verify) mark[3*channels+h*V*D+at] = old;
                row[j] = old*keep;
            }
            #pragma unroll
            for (U p = 0; p < 3; ++p) {
                const float *key = conv+(p+1)*D;
                float sums[4] = {};
                #pragma unroll
                for (U j = 0; j < D/8; ++j)
                    sums[j%4] = __fmaf_rn(row[j], key[8*j+x], sums[j%4]);
                float correction = (conv[4*D+p*V+r]-sum8(sums))*gain[p];
                #pragma unroll
                for (U j = 0; j < D/8; ++j) row[j] += correction*key[8*j+x];
            }
            float sums[4] = {};
            #pragma unroll
            for (U j = 0; j < D/8; ++j) {
                matrix[r*D+8*j+x] = row[j];
                sums[j%4] = __fmaf_rn(row[j], conv[8*j+x], sums[j%4]);
            }
            const float head = sum8(sums);
            if (!x) {
                if (flags & 2) trace[channels+h*V+r] = head;
                gated[r] = head*silu(z[t*sz+h*V+r]);
            }
        }
        __syncthreads();
        if (!warp) {
            float sq = 0.f;
            #pragma unroll
            for (U j = lane; j < V; j += 32) sq += gated[j]*gated[j];
            float rms = 1.f/sqrtf(warp_sum(sq)/V + eps);
            if (!i) inv = rms;
        }
        __syncthreads();
        if (i < V) out[(t*heads+h)*V+i] = gated[i]*inv*norm[h*V+i];
        __syncthreads();
    }
}

#define GDP_ARGS const float *q, const float *k, const float *v, const float *z, \
    const float *alpha, const float *beta, U sq, U sk, U sv, U sz, U sa, U sb, \
    const float *params, float *state, float *out, float eps, U flags, U batch, float *trace
#define GDP_CALL q, k, v, z, alpha, beta, sq, sk, sv, sz, sa, sb, params, state, out, eps, flags, batch, trace
#define GDP_KERNEL(name, D, V) \
    extern "C" __global__ void name(GDP_ARGS) { \
        advance<D, V, false>(GDP_CALL, nullptr, 0); \
    } \
    extern "C" __global__ void name##_verify(GDP_ARGS, float *saved, U stride) { \
        advance<D, V, true>(GDP_CALL, saved, stride); \
    }

GDP_KERNEL(gdp128, 128, 64)
GDP_KERNEL(gdp32, 32, 16)

// The same floats for a long batch, in four launches. Only the matrix has to go word by word, and
// its rows do not depend on one another. The first two launches work in place on the projections.
template<int D, int V>
__device__ __forceinline__ void convolve(float *q, float *k, float *v, U sq, U sk, U sv,
    const float *params, float *state, U heads, U flags, U batch) {
    const U channel = blockIdx.x*blockDim.x + threadIdx.x, qs = heads*D;
    if (channel >= heads*(4*D+3*V)) return;
    float *at = channel < qs ? q+channel : channel < 4*qs ? k+channel-qs : v+channel-4*qs;
    const U step = channel < qs ? sq : channel < 4*qs ? sk : sv;
    Channel filter;
    filter.load(state+3*channel, 1, params+4*channel, flags & 1);
    for (U t = 0; t < batch; ++t, at += step) *at = filter.next(*at);
    filter.save(state+3*channel, 1);
}

// One block a word and head: a warp for Q and one for each K.
template<int D>
__device__ __forceinline__ void normalize(float *q, float *k, U sq, U sk, U heads, U batch) {
    const U t = blockIdx.x/heads, h = blockIdx.x%heads, warp = threadIdx.x/32, lane = threadIdx.x%32;
    if (t >= batch) return;
    float *vec = warp ? k+t*sk+((warp-1)*heads+h)*D : q+t*sq+h*D;
    float x[D/32], squares = 0.f;
    #pragma unroll
    for (U j = 0; j < D/32; ++j) { x[j] = vec[32*j+lane]; squares += x[j]*x[j]; }
    const float scale = warp ? 1.f : 1.f/sqrtf(float(D));
    const float unit = scale/sqrtf(warp_sum(squares)+1.e-6f);
    #pragma unroll
    for (U j = 0; j < D/32; ++j) vec[32*j+lane] = x[j]*unit;
}

// Sixteen rows of one head's matrix a block, eight lanes a row, in registers for the whole batch.
template<int D, int V>
__device__ __forceinline__ void correct(const float *q, const float *k, const float *v, const float *z,
    const float *alpha, const float *beta, U sq, U sk, U sv, U sz, U sa, U sb,
    const float *params, float *state, float *out, U heads, U flags, U batch) {
    const U h = blockIdx.x/(V/16), i = threadIdx.x, x = i%8, r = blockIdx.x%(V/16)*16 + i/8;
    const U channels = heads*(4*D+3*V);
    const float *a = params + 4*channels, *dt = a+heads;
    float *matrix = state + 3*channels + (h*V+r)*D + x;
    __shared__ float vec[4*D], keep, gain[3];
    float row[D/8];
    #pragma unroll
    for (U j = 0; j < D/8; ++j) row[j] = flags & 1 ? 0.f : matrix[8*j];
    for (U t = 0; t < batch; ++t) {
        #pragma unroll
        for (U j = i; j < 4*D; j += 128)
            vec[j] = j < D ? q[t*sq+h*D+j] : k[t*sk+((j/D-1)*heads+h)*D+j%D];
        if (i == 0) {
            float g = alpha[t*sa+h]+dt[h];
            float soft = g > 20.f ? g : g < -20.f ? expf(g) : log1pf(expf(g));
            keep = expf(a[h]*soft);
        }
        if (i < 3) gain[i] = sigmoid(beta[t*sb+i*heads+h]);
        __syncthreads();
        #pragma unroll
        for (U j = 0; j < D/8; ++j) row[j] = row[j]*keep;
        #pragma unroll
        for (U p = 0; p < 3; ++p) {
            const float *key = vec+(p+1)*D;
            float sums[4] = {};
            #pragma unroll
            for (U j = 0; j < D/8; ++j)
                sums[j%4] = __fmaf_rn(row[j], key[8*j+x], sums[j%4]);
            float correction = (v[t*sv+(p*heads+h)*V+r]-sum8(sums))*gain[p];
            #pragma unroll
            for (U j = 0; j < D/8; ++j) row[j] += correction*key[8*j+x];
        }
        float sums[4] = {};
        #pragma unroll
        for (U j = 0; j < D/8; ++j) sums[j%4] = __fmaf_rn(row[j], vec[8*j+x], sums[j%4]);
        const float head = sum8(sums);
        if (!x) out[(t*heads+h)*V+r] = head*silu(z[t*sz+h*V+r]);
        __syncthreads();
    }
    #pragma unroll
    for (U j = 0; j < D/8; ++j) matrix[8*j] = row[j];
}

// One warp a word and head.
template<int V>
__device__ __forceinline__ void scale_heads(const float *norm, float *out, float eps, U heads, U batch) {
    const U at = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x%32;
    if (at >= batch*heads) return;
    float *y = out+at*V;
    float sq = 0.f;
    #pragma unroll
    for (U j = lane; j < V; j += 32) sq += y[j]*y[j];
    const float inv = 1.f/sqrtf(warp_sum(sq)/V + eps);
    #pragma unroll
    for (U j = lane; j < V; j += 32) y[j] = y[j]*inv*norm[at%heads*V+j];
}

#define LONG_ARGS float *q, float *k, float *v, const float *z, const float *alpha, const float *beta, \
    U sq, U sk, U sv, U sz, U sa, U sb, const float *params, float *state, float *out, float eps, U flags, U batch, U heads
#define LONG_KERNELS(name, D, V) \
    extern "C" __global__ void name##_convolve(LONG_ARGS) { \
        convolve<D, V>(q, k, v, sq, sk, sv, params, state, heads, flags, batch); \
    } \
    extern "C" __global__ void name##_normalize(LONG_ARGS) { normalize<D>(q, k, sq, sk, heads, batch); } \
    extern "C" __global__ void name##_correct(LONG_ARGS) { \
        correct<D, V>(q, k, v, z, alpha, beta, sq, sk, sv, sz, sa, sb, params, state, out, heads, flags, batch); \
    } \
    extern "C" __global__ void name##_scale(LONG_ARGS) { \
        scale_heads<V>(params+heads*(4*(4*D+3*V)+2), out, eps, heads, batch); \
    }

LONG_KERNELS(gdp128, 128, 64)
LONG_KERNELS(gdp32, 32, 16)
