// Attention without a table of probabilities, for the head widths of Gemma 4 and Muse Glimmer.
// Prompts use eng-gpu's shared tile; one token splits the rows it sees over many blocks.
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

// Keys and values as half floats, one after the other.
extern "C" __global__ void pack_rows(const float4 *k, const float4 *v, uint2 *out, U count) {
    const U i = blockIdx.x * 128 + threadIdx.x;
    if (i >= count) return;
    const float4 a = k[i], b = v[i];
    out[i] = make_uint2(pack(a.x, a.y), pack(a.z, a.w));
    out[count + i] = make_uint2(pack(b.x, b.y), pack(b.z, b.w));
}

// H query heads share the panels of one key head. A 512-wide head takes two blocks, each with
// half of the value columns, to stay within the registers.
#define PROMPT(D,H,V) \
extern "C" __global__ void prompt_##D(const float *q, const __half *kv, float *out, \
        U heads, U banks, U seen, U batch, U window, float scale) { \
    prompt_flash::run<D,16,H,V>(q, kv, kv + seen*banks*D, out, heads, banks, seen, batch, scale, window); \
}
PROMPT(128,4,128)
PROMPT(256,2,256)
PROMPT(512,4,256)

// RMS norm in place, one block a head. `d` is a multiple of 128.
extern "C" __global__ void head_norm(float *x, const float *gain, U d, float eps) {
    const U i = threadIdx.x;
    x += size_t(blockIdx.x) * d;
    __shared__ float sums[4];
    float v = 0;
    for (U j = i; j < d; j += 128) v = fmaf(x[j], x[j], v);
    #pragma unroll
    for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(mask, v, s);
    if (!(i % 32)) sums[i/32] = v;
    __syncthreads();
    const float scale = rsqrtf(((sums[0] + sums[1]) + (sums[2] + sums[3])) / float(d) + eps);
    for (U j = i; j < d; j += 128) x[j] *= scale * gain[j];
}

// A block shares one key and value load across N adjacent queries.
// Each half warp follows every eighth row. Merge these eight partials in
// column order without changing the sequence of floating-point operations.
// The grouping follows llama.cpp b13707's fattn.cu (MIT, see
// eng-gpu/kernels/LICENSE-ggml). The dot products and softmax stay in F32.
template<U D, U N>
static __device__ __forceinline__ void run_part(const float *q, const float *keys, const float *values,
        float *tmp, U heads, U banks, U seen, U parts, float scale) {
    constexpr bool ahead = D < 512 && N < 8;
    const U part = blockIdx.x / (heads/N);
    const U h = blockIdx.x % (heads/N)*N;
    const U i = threadIdx.x, lane = i % 16, group = i / 16;
    const U start = U((unsigned long long)part * seen / parts), end = U((part + 1ull) * seen / parts);
    const U off = h / (heads / banks) * D + lane * 2;
    float2 query[N][D/32], acc[N][D/32] = {};
    #pragma unroll
    for (U r = 0; r < N; ++r) {
        #pragma unroll
        for (U j = 0; j < D/32; ++j)
            query[r][j] = *reinterpret_cast<const float2 *>(q + (h+r)*D + lane*2 + j*32);
    }
    float high[N] = {}, total[N] = {};
    #pragma unroll
    for (U r = 0; r < N; ++r) high[r] = -1e30f;
    for (U t = start + group; t < end; t += 8) {
        const U base = t * banks * D + off;
        float2 early[D/32];
        if (ahead) {
            #pragma unroll
            for (U j = 0; j < D/32; ++j)
                early[j] = *reinterpret_cast<const float2 *>(values + base + j*32);
        }
        float dot[N] = {};
        #pragma unroll
        for (U j = 0; j < D/32; ++j) {
            const float2 k = *reinterpret_cast<const float2 *>(keys + base + j*32);
            #pragma unroll
            for (U r = 0; r < N; ++r) {
                dot[r] = fmaf(query[r][j].x, k.x, dot[r]);
                dot[r] = fmaf(query[r][j].y, k.y, dot[r]);
            }
        }
        float f[N], p[N];
        #pragma unroll
        for (U r = 0; r < N; ++r) {
            #pragma unroll
            for (int d = 8; d; d >>= 1) dot[r] += __shfl_xor_sync(0xffffu << (i & 16), dot[r], d, 16);
            const float score = scale * dot[r], next = fmaxf(high[r], score);
            f[r] = __expf(high[r] - next);
            p[r] = __expf(score - next);
            high[r] = next;
            total[r] = fmaf(total[r], f[r], p[r]);
        }
        #pragma unroll
        for (U j = 0; j < D/32; ++j) {
            const float2 v = ahead ? early[j] : *reinterpret_cast<const float2 *>(values + base + j*32);
            #pragma unroll
            for (U r = 0; r < N; ++r) {
                acc[r][j].x = fmaf(p[r], v.x, f[r] * acc[r][j].x);
                acc[r][j].y = fmaf(p[r], v.y, f[r] * acc[r][j].y);
            }
        }
    }
    __shared__ float top[8], sum[8], vectors[8][D];
    #pragma unroll
    for (U r = 0; r < N; ++r) {
        if (r) __syncthreads();
        if (!lane) { top[group] = high[r]; sum[group] = total[r]; }
        #pragma unroll
        for (U j = 0; j < D/32; ++j) {
            vectors[group][lane*2 + j*32] = acc[r][j].x;
            vectors[group][lane*2 + j*32 + 1] = acc[r][j].y;
        }
        __syncthreads();
        float peak = top[0], den = 0, out[D/128] = {};
        #pragma unroll
        for (U j = 1; j < 8; ++j) peak = fmaxf(peak, top[j]);
        #pragma unroll
        for (U j = 0; j < 8; ++j) {
            const float w = __expf(top[j] - peak);
            den = fmaf(w, sum[j], den);
            #pragma unroll
            for (U e = 0; e < D/128; ++e) out[e] = fmaf(w, vectors[j][i + e*128], out[e]);
        }
        const U slot = (h+r) * parts + part;
        #pragma unroll
        for (U e = 0; e < D/128; ++e) tmp[slot*D + i + e*128] = out[e];
        if (!i) {
            tmp[heads*parts*D + slot*2] = peak;
            tmp[heads*parts*D + slot*2 + 1] = den;
        }
    }
}


// As in llama.cpp b13707's Ampere split for a single token at D=512,
// a 128-thread block shares a stripe of at most 64 K/V rows over eight
// queries. Keep F32 and carry the same online rescaling factors through
// the value pass so the ordinary join gets identical partials.
template<>
__device__ __forceinline__ void run_part<512,8>(const float *q, const float *keys, const float *values,
        float *tmp, U heads, U banks, U seen, U parts, float scale) {
    constexpr U D = 512;
    const U h = blockIdx.x % (heads/8)*8, part = blockIdx.x / (heads/8);
    const U i = threadIdx.x, lane = i % 16, group = i / 16;
    const U start = U((unsigned long long)part * seen / parts), end = U((part + 1ull) * seen / parts);
    // A long part has more than 64 rows. Store the same running-softmax
    // factors in the free space after all the partial sums and metadata.
    const bool spill = end - start > 64;
    float2 *extra = reinterpret_cast<float2 *>(tmp + size_t(heads)*parts*(D+2));
    const U bank = h / (heads / banks);
    __shared__ float query[8][D], top[8][8], sum[8][8];
    __shared__ float2 factor[64][8];
    #pragma unroll
    for (U j = 0; j < 8*D; j += 128)
        query[(j+i)/D][(j+i)%D] = q[h*D+j+i];
    __syncthreads();
    float high[8], total[8] = {};
    #pragma unroll
    for (U r = 0; r < 8; ++r) high[r] = -1e30f;
    for (U t = start + group; t < end; t += 8) {
        const U base = (t*banks + bank)*D + lane*2;
        float dot[8] = {};
        #pragma unroll 4
        for (U j = 0; j < D/32; ++j) {
            const float2 k = *reinterpret_cast<const float2 *>(keys + base + j*32);
            #pragma unroll
            for (U r = 0; r < 8; ++r) {
                dot[r] = fmaf(query[r][lane*2+j*32], k.x, dot[r]);
                dot[r] = fmaf(query[r][lane*2+j*32+1], k.y, dot[r]);
            }
        }
        #pragma unroll
        for (U r = 0; r < 8; ++r) {
            #pragma unroll
            for (int d = 8; d; d >>= 1) dot[r] += __shfl_xor_sync(0xffffu << (i & 16), dot[r], d, 16);
            const float score = scale * dot[r], next = fmaxf(high[r], score);
            const float f = __expf(high[r] - next), p = __expf(score - next);
            if (!lane) {
                if (spill) extra[size_t(h)*seen + size_t(t)*8 + r] = make_float2(f, p);
                else factor[t-start][r] = make_float2(f, p);
            }
            high[r] = next;
            total[r] = fmaf(total[r], f, p);
        }
    }
    if (!lane) {
        #pragma unroll
        for (U r = 0; r < 8; ++r) { top[r][group] = high[r]; sum[r][group] = total[r]; }
    }
    __syncthreads();
    float out[8][4] = {}, peak[8], den[8] = {};
    #pragma unroll
    for (U r = 0; r < 8; ++r) {
        peak[r] = top[r][0];
        #pragma unroll
        for (U g = 1; g < 8; ++g) peak[r] = fmaxf(peak[r], top[r][g]);
    }
    for (U g = 0; g < 8; ++g) {
        float acc[8][4] = {};
        for (U t = start+g; t < end; t += 8) {
            const float4 v = *reinterpret_cast<const float4 *>(values+(t*banks+bank)*D+i*4);
            #pragma unroll
            for (U r = 0; r < 8; ++r) {
                const float2 fp = spill ? extra[size_t(h)*seen + size_t(t)*8 + r] : factor[t-start][r];
                acc[r][0] = fmaf(fp.y, v.x, fp.x * acc[r][0]);
                acc[r][1] = fmaf(fp.y, v.y, fp.x * acc[r][1]);
                acc[r][2] = fmaf(fp.y, v.z, fp.x * acc[r][2]);
                acc[r][3] = fmaf(fp.y, v.w, fp.x * acc[r][3]);
            }
        }
        #pragma unroll
        for (U r = 0; r < 8; ++r) {
            const float w = __expf(top[r][g] - peak[r]);
            den[r] = fmaf(w,sum[r][g],den[r]);
            #pragma unroll
            for (U e = 0; e < 4; ++e) out[r][e] = fmaf(w,acc[r][e],out[r][e]);
        }
    }
    #pragma unroll
    for (U r = 0; r < 8; ++r) {
        const U slot = (h+r)*parts+part;
        #pragma unroll
        for (U e = 0; e < 4; ++e) tmp[slot*D+i*4+e] = out[r][e];
        if (!i) {
            tmp[heads*parts*D + slot*2] = peak[r];
            tmp[heads*parts*D + slot*2 + 1] = den[r];
        }
    }
}

// One block a head joins its parts, of which there are at most 128.
template<U D>
static __device__ __forceinline__ void run_join(const float *tmp, float *out, U heads, U parts) {
    const U h = blockIdx.x, i = threadIdx.x;
    const float *meta = tmp + heads*parts*D + 2*h*parts;
    __shared__ float weights[128], sums[4], peaks[4];
    const float high = i < parts ? meta[2*i] : -1e30f;
    float top = high;
    #pragma unroll
    for (int d = 16; d; d >>= 1) top = fmaxf(top, __shfl_xor_sync(mask, top, d));
    if (!(i % 32)) peaks[i/32] = top;
    __syncthreads();
    top = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    const float w = __expf(high - top);
    weights[i] = w;
    float total = i < parts ? w * meta[2*i + 1] : 0;
    #pragma unroll
    for (int d = 16; d; d >>= 1) total += __shfl_xor_sync(mask, total, d);
    if (!(i % 32)) sums[i/32] = total;
    __syncthreads();
    const float den = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    #pragma unroll
    for (U e = 0; e < D/128; ++e) {
        float a = 0;
        #pragma unroll 8
        for (U j = 0; j < parts; ++j) a = fmaf(weights[j], tmp[(h*parts + j)*D + i + e*128], a);
        out[h*D + i + e*128] = a / den;
    }
}

#define STEP(D) \
extern "C" __global__ void join_##D(const float *tmp, float *out, U heads, U parts) { \
    run_join<D>(tmp, out, heads, parts); \
} \
extern "C" __global__ void step_join_##D(const float *tmp, float *out, U heads, \
        const U *cursor, U window, U limit) { \
    const U seen = min(*cursor + 1, window); \
    run_join<D>(tmp, out, heads, min(limit, (seen + 63) / 64)); \
}
STEP(128)
STEP(256)
STEP(512)

// Eager steps and captured steps share all arithmetic. On replay the
// cursor chooses the active partitions inside the recorded grid.
#define PART(NAME,D,N) \
extern "C" __global__ void part_##NAME(const float *q, const float *keys, const float *values, float *tmp, \
        U heads, U banks, U seen, U parts, float scale) { \
    run_part<D,N>(q, keys, values, tmp, heads, banks, seen, parts, scale); \
} \
extern "C" __global__ void step_part_##NAME(const float *q, const float *keys, const float *values, \
        float *tmp, U heads, U banks, const U *cursor, U window, U limit, float scale) { \
    const U end = *cursor + 1, seen = min(end, window); \
    const U parts = min(limit, (seen + 63) / 64); \
    if (blockIdx.x >= (heads/N) * parts) return; \
    const size_t start = size_t(end - seen) * banks * D; \
    run_part<D,N>(q, keys + start, values + start, tmp, heads, banks, seen, parts, scale); \
}
PART(128,128,2)
PART(256,256,1)
PART(512,512,2)
PART(group_128,128,8)
PART(group_512,512,8)

// The query output buffer holds two new KV rows until this copy. The
// cursor points to the absolute position or the local cache's next row.
extern "C" __global__ void step_store(const float2 *kv, float2 *keys, float2 *values,
        const U *cursor, U pairs) {
    const U i = blockIdx.x * 128 + threadIdx.x;
    if (i >= pairs) return;
    const size_t at = size_t(*cursor) * pairs + i;
    keys[at] = kv[i];
    values[at] = kv[pairs+i];
}
