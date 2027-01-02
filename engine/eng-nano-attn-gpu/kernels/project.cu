// The projections of nattn_project for many tokens: the same floats, with each weight decoded once
// for a group of tokens and each input read once for eight rows. `d` is a multiple of 128.
// Refresh the embedded PTX with `make project`.

#include "weight.cuh"
#include "bf16.cuh"

typedef unsigned long long u64;

static constexpr U ANY = ~0u;

// One copy of the decoder for the rarer formats, to keep the PTX small.
static __device__ __noinline__ float any_weight(const void *w, U i, U kind) { return weight(w, i, kind); }

template<U fixed>
static __device__ __forceinline__ float value(const void *w, U i, U kind) {
    return fixed == ANY ? any_weight(w, i, kind) : weight(w, i, fixed);
}

// The stored formats of these matrices get their own copy; `kind` decides in the others.
#define BY_KIND(f, ...) switch (kind) { \
    case 8: f<8>(__VA_ARGS__); break; \
    case 12: f<12>(__VA_ARGS__); break; \
    case 21: f<21>(__VA_ARGS__); break; \
    case 23: f<23>(__VA_ARGS__); break; \
    case 30: f<30>(__VA_ARGS__); break; \
    default: f<ANY>(__VA_ARGS__); }

// A lane's share of eight rows by eight tokens, each sum in the order of row_dot in nanoattn.cu.
template<U fixed>
static __device__ __forceinline__ void rows_of(float (&s)[8][8], float (*held)[128], const void *w, const float *x, U first, U token, U d, U rows, U tokens, U kind, U piece) {
    const U warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll 1
    for (U j = warp * piece + lane; j < (warp + 1) * piece; j += 32) {
        // Every thread keeps its own eight weights, so this needs no barrier.
        #pragma unroll 1
        for (U r = 0; r < 8; ++r) held[r][threadIdx.x] = value<fixed>(w, min(first + r, rows - 1) * d + j, kind);
        float in[8];
        #pragma unroll
        for (U t = 0; t < 8; ++t) in[t] = x[(u64) min(token + t, tokens - 1) * d + j];
        #pragma unroll
        for (U r = 0; r < 8; ++r) {
            const float v = held[r][threadIdx.x];
            #pragma unroll
            for (U t = 0; t < 8; ++t) s[r][t] = __fmaf_rn(v, in[t], s[r][t]);
        }
    }
}

// Eight rows by sixteen tokens a block, one thread a sum, added left to right like ordered_dot.
template<U fixed>
static __device__ __forceinline__ void ordered_of(float (*weights)[32], float (*in)[32], const void *w, const float *x, unsigned short *out, U d, U rows, U tokens, U kind) {
    const U across = (rows + 7) / 8, first = blockIdx.x % across * 8, token = blockIdx.x / across * 16;
    const U i = threadIdx.x, r = i / 16, t = i % 16;
    if (token >= tokens || blockDim.x != 128) return;
    float sum = 0.0f;
    #pragma unroll 1
    for (U j = 0; j < d; j += 32) {
        #pragma unroll
        for (U n = i; n < 256; n += 128) weights[n / 32][n % 32] = value<fixed>(w, min(first + n / 32, rows - 1) * d + j + n % 32, kind);
        #pragma unroll
        for (U n = i; n < 512; n += 128) in[n / 32][n % 32] = x[(u64) min(token + n / 32, tokens - 1) * d + j + n % 32];
        __syncthreads();
        #pragma unroll
        for (U n = 0; n < 32; ++n) sum += weights[r][n] * in[t][n];
        __syncthreads();
    }
    if (first + r < rows && token + t < tokens) out[(u64) (token + t) * rows + first + r] = to_bf16(sum);
}

extern "C" __global__ void nattn_rows(const void *w, const float *x, float *out, U d, U rows, U tokens, U kind, U split, float scale) {
    __shared__ float part[4][64], held[8][128];
    const U across = (rows + 7) / 8, first = blockIdx.x % across * 8, token = blockIdx.x / across * 8;
    if (token >= tokens || blockDim.x != 128) return;
    float s[8][8] = {};
    if (threadIdx.x / 32 < split) { BY_KIND(rows_of, s, held, w, x, first, token, d, rows, tokens, kind, d / split) }
    #pragma unroll
    for (U n = 0; n < 64; ++n) {
        const float v = finish_dot(s[n / 8][n % 8]);
        if (threadIdx.x % 32 == 0) part[threadIdx.x / 32][n] = v;
    }
    __syncthreads();
    const U n = threadIdx.x, r = first + n / 8, t = token + n % 8;
    if (n < 64 && r < rows && t < tokens) out[(u64) t * rows + r] = (part[0][n] + part[1][n] + part[2][n] + part[3][n]) * scale;
}

// `out` starts at the call's first cell.
extern "C" __global__ void nattn_ordered(const void *w, const float *x, unsigned short *out, U d, U rows, U tokens, U kind) {
    __shared__ float weights[8][32], in[16][32];
    BY_KIND(ordered_of, weights, in, w, x, out, d, rows, tokens, kind)
}
