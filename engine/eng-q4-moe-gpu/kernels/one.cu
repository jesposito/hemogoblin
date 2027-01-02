// One token's experts with inputs rounded to int8, and its mixers in floats, for compute capability 8.0 and later.
// The dot products are llama.cpp's own: vecdotq.cuh at 4066b9d406ec1dd4f82809cd735f515adca607ce
// (MIT, see eng-gpu/kernels/LICENSE-ggml). The session launches blocks of 128 threads, so four warps a block.
// Refresh the embedded PTX with `make one`. With MORE defined only the expert kernels of the less common
// formats are built, a module of its own that loads when a file needs it.
#include "vecdotq.cuh"

using U = unsigned;

static __device__ __forceinline__ U warp() { return (blockIdx.x * blockDim.x + threadIdx.x) / 32; }

static __device__ __forceinline__ float total(float v) { return warp_reduce_sum<32>(v); }

#ifndef MORE
// Groups of 32 floats to int8 with one scale a group, one warp each: `first` groups of `a`, then
// `second` of `b`.
extern "C" __global__ void one_pack(const float *a, const float *b, block_q8_1 *q, U first, U second) {
    const U i = warp(), lane = threadIdx.x % 32;
    if (i >= first + second) return;
    const float v = i < first ? a[i * 32 + lane] : b[(i - first) * 32 + lane];
    const float d = warp_reduce_max<32>(fabsf(v)) / 127.0f;
    const int r = d > 0.0f ? (int) roundf(v / d) : 0;
    q[i].qs[lane] = (int8_t) r;
    const int sum = warp_reduce_sum<32>(r);
    if (lane == 0) q[i].ds = make_half2(__float2half(d), __float2half((float) sum * d));
}
#endif

// This lane's share of the product of `k` values starting at weight block `at` with `q`.
template <int QI, int VDR, float (*DOT)(const void *__restrict__, const block_q8_1 *__restrict__, const int &, const int &)>
static __device__ __forceinline__ float lane_dot(const void *w, U at, const block_q8_1 *q, U k, U width) {
    const U lane = threadIdx.x % 32;
    float acc = 0.0f;
    for (U b = lane / (QI / VDR); b < k / width; b += VDR * 32 / QI) acc += DOT(w, q + b * (width / 32), (int) (at + b), (int) (VDR * (lane % (QI / VDR))));
    return acc;
}

#define IQ3(w, at, q, k) lane_dot<QI3_S, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1>(w, at, q, k, 256)
#define IQ3X(w, at, q, k) lane_dot<QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1>(w, at, q, k, 256)
#define IQ4(w, at, q, k) lane_dot<QI4_XS, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(w, at, q, k, 256)
#define Q4K(w, at, q, k) lane_dot<QI4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(w, at, q, k, 256)
#define Q5K(w, at, q, k) lane_dot<QI5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(w, at, q, k, 256)
#define Q6K(w, at, q, k) lane_dot<QI6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(w, at, q, k, 256)
#define Q80(w, at, q, k) lane_dot<QI8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(w, at, q, k, 32)

#ifndef MORE
// The `k` largest of `n` router logits, likeliest first and ties to the lower index, with their
// shares of the chosen experts' softmax. One warp; `n` a multiple of 32 up to 512, `k` up to 32.
extern "C" __global__ void one_pick(const float *logits, U *ids, float *weights, U n, U k, float floor) {
    const U lane = threadIdx.x, per = n / 32;
    if (blockIdx.x != 0 || lane >= 32 || per > 16) return;
    float v[16], top = -INFINITY, sum = 0.0f;
    for (U i = 0; i < per; ++i) top = fmaxf(top, v[i] = logits[i * 32 + lane]);
    top = warp_reduce_max<32>(top);
    for (U i = 0; i < per; ++i) sum += v[i] = expf(v[i] - top);
    const float inv = 1.0f / total(sum);
    // A share is never negative, so its bits order as the number does. 0 marks one already taken.
    unsigned long long key[16];
    for (U i = 0; i < per; ++i) key[i] = (unsigned long long) __float_as_uint(v[i] * inv) << 32 | (0xffffffffu - (i * 32 + lane));
    U id = 0;
    float share = 0.0f, chosen = 0.0f;
    for (U r = 0; r < k; ++r) {
        unsigned long long best = 0;
        for (U i = 0; i < per; ++i) best = key[i] > best ? key[i] : best;
        for (int half = 16; half > 0; half >>= 1) {
            const unsigned long long other = __shfl_xor_sync(0xffffffffu, best, half);
            best = other > best ? other : best;
        }
        for (U i = 0; i < per; ++i) if (key[i] == best) key[i] = 0;
        const float p = __uint_as_float((U) (best >> 32));
        chosen += p;
        if (r == lane) { id = 0xffffffffu - (U) best; share = p; }
    }
    if (lane < k) { ids[lane] = id; weights[lane] = share / fmaxf(chosen, floor); }
}
#endif

// hidden[g][r] = SiLU(gate row . x) * (up row . x) for the rows of expert ids[g], two rows a warp.
// An id outside the bank leaves its rows as they are. WIDTH is how many weights a block holds.
#define HIDDEN(NAME, DOT, WIDTH) \
extern "C" __global__ void NAME(const void *gate, const void *up, const block_q8_1 *q, const U *ids, float *hidden, U d, U ff, U used, U banks) { \
    const U i = warp(), g = i / (ff / 2), r = i % (ff / 2) * 2; \
    if (g >= used || ids[g] >= banks) return; \
    const U at = (ids[g] * ff + r) * (d / WIDTH), next = at + d / WIDTH; \
    const float a = total(DOT(gate, at, q, d)), b = total(DOT(up, at, q, d)); \
    const float s = total(DOT(gate, next, q, d)), t = total(DOT(up, next, q, d)); \
    const U lane = threadIdx.x % 32; \
    if (lane == 0) hidden[g * ff + r] = a / (1.0f + expf(-a)) * b; \
    if (lane == 1) hidden[g * ff + r + 1] = s / (1.0f + expf(-s)) * t; \
}
#ifndef MORE
HIDDEN(one_hidden_12, Q4K, 256)
HIDDEN(one_hidden_13, Q5K, 256)
HIDDEN(one_hidden_21, IQ3, 256)
HIDDEN(one_hidden_23, IQ4, 256)
#else
HIDDEN(one_hidden_14, Q6K, 256)
HIDDEN(one_hidden_8, Q80, 32)
HIDDEN(one_hidden_18, IQ3X, 256)
#endif

// out[j] = sum of weights * (down row . hidden) + sigmoid(gate) * (shared down row . shared).
// `q` holds the experts' packed hidden values, then the shared expert's. One warp a row.
#define OUT(NAME, DOT, WIDTH) \
extern "C" __global__ void NAME(const void *down, const void *sdown, const block_q8_1 *q, const float *gate, const U *ids, \
                                const float *weights, float *out, U d, U ff, U sff, U used) { \
    const U j = warp(); \
    if (j >= d) return; \
    float acc = Q80(sdown, j * (sff / 32), q + used * (ff / 32), sff) / (1.0f + expf(-gate[0])); \
    for (U e = 0; e < used; ++e) acc += weights[e] * DOT(down, (ids[e] * d + j) * (ff / WIDTH), q + e * (ff / 32), ff); \
    acc = total(acc); \
    if (threadIdx.x % 32 == 0) out[j] = acc; \
}
#ifndef MORE
OUT(one_out_12, Q4K, 256)
OUT(one_out_13, Q5K, 256)
OUT(one_out_14, Q6K, 256)
#else
OUT(one_out_8, Q80, 32)
OUT(one_out_18, IQ3X, 256)
OUT(one_out_21, IQ3, 256)
#endif

#ifndef MORE
// Mixer, first launch: u = x / sqrt(mean(x^2) + eps) * w for each `d`-wide row, one block a row.
// Row s uses weight row s % streams. Prompts use it too: `d` is a multiple of 128, at most 2,048.
extern "C" __global__ void one_norm(const float *x, const float *w, float *u, U d, U streams, U rows, float eps) {
    __shared__ float part[4];
    const U s = blockIdx.x, lane = threadIdx.x % 32, mine = threadIdx.x / 32, n = d / 128;
    if (s >= rows) return;
    const unsigned long long at = (unsigned long long) s * d;
    const U wt = s % streams * d;
    float v[16], g[16];
    #pragma unroll
    for (U j = 0; j < 16; ++j) {
        v[j] = j < n ? x[at + j * 128 + threadIdx.x] : 0.0f;
        g[j] = j < n ? w[wt + j * 128 + threadIdx.x] : 0.0f;
    }
    float sq = 0.0f;
    #pragma unroll
    for (U j = 0; j < 16; ++j) sq += v[j] * v[j];
    sq = total(sq);
    if (lane == 0) part[mine] = sq;
    __syncthreads();
    const float scale = 1.0f / sqrtf((part[0] + part[1] + part[2] + part[3]) / (float) d + eps);
    #pragma unroll
    for (U j = 0; j < 16; ++j) if (j < n) u[at + j * 128 + threadIdx.x] = v[j] * scale * g[j];
}

// This warp's share of a Q8_0 row starting at block `at` times floats, `k` a multiple of 32.
template <U N>
static __device__ __forceinline__ float ahead_dot(const block_q8_0 *w, U at, const float *x, U k) {
    const U lane = threadIdx.x % 32;
    float acc = 0.0f;
    #pragma unroll 1
    for (U b = 0; b < k / 32; b += N) {
        half d[N];
        int q[N];
        float v[N];
        #pragma unroll
        for (U j = 0; j < N; ++j) {
            d[j] = *(const half *) &w[at + b + j].d;
            q[j] = w[at + b + j].qs[lane];
            v[j] = x[(b + j) * 32 + lane];
        }
        #pragma unroll
        for (U j = 0; j < N; ++j) acc += __half2float(d[j]) * (float) q[j] * v[j];
    }
    return acc;
}

// Mixer, second launch: one block a row of `down`. low = SiLU(row . u * share) for the first
// `rank` rows, logits = row . u * share for the `extra` after them.
extern "C" __global__ void one_down(const block_q8_0 *down, const float *u, float *low, float *logits, U wide, U rank, U extra, float share) {
    __shared__ float part[4];
    const U r = blockIdx.x, mine = threadIdx.x / 32, piece = wide / 4;
    if (r >= rank + extra) return;
    const float p = total(ahead_dot<16>(down, (r * wide + mine * piece) / 32, u + mine * piece, piece));
    if (threadIdx.x % 32 == 0) part[mine] = p;
    __syncthreads();
    if (threadIdx.x != 0) return;
    const float v = (part[0] + part[1] + part[2] + part[3]) * share;
    if (r < rank) low[r] = v / (1.0f + expf(-v));
    else logits[r - rank] = v;
}

// Mixer, third launch: one warp a channel. out[j] = share * sum over streams of u * sigmoid(up row . low).
extern "C" __global__ void one_up(const block_q8_0 *up, const float *u, const float *low, float *out, U d, U streams, U rank, float share) {
    const U j = warp(), lane = threadIdx.x % 32;
    if (j >= d) return;
    half h[4][8];
    int q[4][8];
    float v[8], r[4];
    #pragma unroll
    for (U b = 0; b < 8; ++b) v[b] = low[b * 32 + lane];
    #pragma unroll
    for (U s = 0; s < 4; ++s) {
        r[s] = u[s * d + j];
        #pragma unroll
        for (U b = 0; b < 8; ++b) {
            const block_q8_0 *w = up + (s * d + j) * 8 + b;
            h[s][b] = *(const half *) &w->d;
            q[s][b] = w->qs[lane];
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (U s = 0; s < 4; ++s) {
        float acc = 0.0f;
        #pragma unroll
        for (U b = 0; b < 8; ++b) acc += __half2float(h[s][b]) * (float) q[s][b] * v[b];
        sum += r[s] / (1.0f + expf(-total(acc)));
    }
    if (lane == 0) out[j] = sum * share;
}
#endif
