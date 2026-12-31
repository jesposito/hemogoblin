// Nano's sparse multi-query attention over a resident cache: BF16 keys and values, FP8 E4M3
// indexer keys, top-k selection by indexer score. Every buffer holds one token after another;
// token t of a call sits in cache cell base + t and sees cells 0..base + t. The session
// launches blocks of 128 threads. Refresh the embedded PTX with `make ptx`.

#include "weight.cuh"

#define BLOCK 128u

typedef unsigned long long u64;

// The sum of `v` over the block, in every thread.
static __device__ __forceinline__ float block_sum(float v, float *part) {
    part[threadIdx.x] = v;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    v = part[0];
    __syncthreads();
    return v;
}

static __device__ __forceinline__ float block_max(float v, float *part) {
    part[threadIdx.x] = v;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] = fmaxf(part[threadIdx.x], part[threadIdx.x + half]);
        __syncthreads();
    }
    v = part[0];
    __syncthreads();
    return v;
}

// One matrix row times x, in every thread; see nanomoe.cu.
static __device__ __forceinline__ float row_dot(const void *w, unsigned at, const float *x, unsigned k, unsigned kind, unsigned split, float *part) {
    const unsigned q = threadIdx.x / 32;
    const unsigned piece = k / split;
    float v = 0.0f;
    if (q < split) v = dot(w, at + piece * q, x + piece * q, piece, kind);
    if (threadIdx.x % 32 == 0) part[q] = v;
    __syncthreads();
    v = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return v;
}

// One matrix row times x, valid in thread 0: products in parallel, then added left to right
// like a plain f32 loop. A value that is rounded for the cache (BF16, FP8) must land on the
// reference's side of a rounding boundary, and a regrouped sum sometimes does not.
static __device__ __forceinline__ float ordered_dot(const void *w, unsigned at, const float *x, unsigned k, unsigned kind, float *part) {
    float sum = 0.0f;
    for (unsigned first = 0; first < k; first += BLOCK) {
        const unsigned j = first + threadIdx.x;
        part[threadIdx.x] = j < k ? weight(w, at + j, kind) * x[j] : 0.0f;
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned n = k - first < BLOCK ? k - first : BLOCK;
            for (unsigned i = 0; i < n; ++i) sum += part[i];
        }
        __syncthreads();
    }
    return sum;
}

// BF16, ties to even.
static __device__ __forceinline__ unsigned short to_bf16(float x) {
    const unsigned bits = __float_as_uint(x);
    if (!isfinite(x)) return (unsigned short) ((bits >> 16) | ((bits & 0xffffu) ? 1u : 0u));
    return (unsigned short) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float from_bf16(unsigned short b) { return __uint_as_float((unsigned) b << 16); }

// FP8 E4M3FN as Strata rounds it: halves away from zero, magnitudes clamped to 448, steps of
// 1/512 below 1/64, zero for a value that is not finite.
static __device__ __forceinline__ unsigned char to_e4m3(float x) {
    if (!isfinite(x)) return 0;
    const unsigned sign = x < 0.0f ? 0x80u : 0u;
    const float ax = fminf(fabsf(x), 448.0f);
    if (ax < 0.015625f) {
        const unsigned m = (unsigned) floorf(ax * 512.0f + 0.5f);
        return (unsigned char) (sign | (m < 7u ? m : 7u));
    }
    const unsigned bits = __float_as_uint(ax);
    unsigned e = (bits >> 23) - 120u;
    unsigned m = ((bits & 0x7fffffu) + 0x80000u) >> 20;
    if (m == 8u) { m = 0u; e += 1u; }
    if (e >= 15u) { e = 15u; m = m < 6u ? m : 6u; }
    return (unsigned char) (sign | (e << 3) | m);
}

static __device__ __forceinline__ float from_e4m3(unsigned char v) {
    const unsigned e = (v >> 3) & 15u;
    const float m = (float) (v & 7u);
    const float s = (v & 0x80u) ? -1.0f : 1.0f;
    if (e == 15u && (v & 7u) == 7u) return 0.0f;
    if (e == 0u) return s * m / 512.0f;
    return s * (1.0f + m * 0.125f) * __uint_as_float((e + 120u) << 23);
}

// out = (x - mean) / sqrt(variance + eps) * w + b over one `n`-wide row, in every thread's share.
static __device__ __forceinline__ void layer_norm(const float *x, const float *w, const float *b, unsigned n, float eps, float *part, float &mean, float &scale) {
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) sum += x[i];
    mean = block_sum(sum, part) / (float) n;
    float var = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) var += (x[i] - mean) * (x[i] - mean);
    scale = 1.0f / sqrtf(block_sum(var, part) / (float) n + eps);
}

// First launch: one block a token. xn = LayerNorm(x) with the indexer's query norm.
extern "C" __global__ void nattn_xnorm(const float *x, const float *w, const float *b, float *xn, unsigned d, unsigned tokens, float eps) {
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *xt = x + (u64) t * d;
    float mean, scale;
    layer_norm(xt, w, b, d, eps, part, mean, scale);
    for (unsigned i = threadIdx.x; i < d; i += BLOCK) xn[(u64) t * d + i] = (xt[i] - mean) * scale * w[i] + b[i];
}

// Second launch: one block for each row of the six projections of each token. q and the
// indexer query stay floats; the key and value rows go into the cache as BF16; `raw` is the
// indexer key before its norm; `head` is proj . x times `head_scale`.
extern "C" __global__ void nattn_project(const void *wq, const void *wk, const void *wv, const void *wik, const void *wiq, const void *wproj,
                                         const float *x, const float *xn, float *q, unsigned short *keys, unsigned short *values, float *raw,
                                         float *iq, float *head, unsigned d, unsigned heads, unsigned hs, unsigned iheads, unsigned isize,
                                         unsigned tokens, u64 base, unsigned split, float head_scale, unsigned kq, unsigned kk, unsigned kv,
                                         unsigned kik, unsigned kiq, unsigned kproj, unsigned ordered, unsigned noq) {
    __shared__ float part[BLOCK];
    const unsigned nq = heads * hs, niq = iheads * isize;
    const unsigned rows = nq + 2 * hs + isize + niq + iheads;
    const unsigned t = blockIdx.x / rows;
    unsigned r = blockIdx.x % rows;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *xt = x + (u64) t * d;
    const u64 cell = base + t;
    if (r < nq) {
        // With `noq` the caller computes q elsewhere.
        if (noq) return;
        const float v = row_dot(wq, r * d, xt, d, kq, split, part);
        if (threadIdx.x == 0) q[(u64) t * nq + r] = v;
        return;
    }
    r -= nq;
    if (r < hs) {
        const float v = ordered ? ordered_dot(wk, r * d, xt, d, kk, part) : row_dot(wk, r * d, xt, d, kk, split, part);
        if (threadIdx.x == 0) keys[cell * hs + r] = to_bf16(v);
        return;
    }
    r -= hs;
    if (r < hs) {
        const float v = ordered ? ordered_dot(wv, r * d, xt, d, kv, part) : row_dot(wv, r * d, xt, d, kv, split, part);
        if (threadIdx.x == 0) values[cell * hs + r] = to_bf16(v);
        return;
    }
    r -= hs;
    if (r < isize) {
        const float v = row_dot(wik, r * d, xt, d, kik, split, part);
        if (threadIdx.x == 0) raw[(u64) t * isize + r] = v;
        return;
    }
    r -= isize;
    if (r < niq) {
        const float v = row_dot(wiq, r * d, xn + (u64) t * d, d, kiq, split, part);
        if (threadIdx.x == 0) iq[(u64) t * niq + r] = v;
        return;
    }
    r -= niq;
    const float v = row_dot(wproj, r * d, xt, d, kproj, split, part);
    if (threadIdx.x == 0) head[(u64) t * iheads + r] = v * head_scale;
}

// Third launch: one block a token. The indexer key is LayerNorm(raw), stored as FP8.
extern "C" __global__ void nattn_key(const float *raw, const float *w, const float *b, unsigned char *index, unsigned isize, unsigned tokens, u64 base, float eps) {
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *rt = raw + (u64) t * isize;
    float mean, scale;
    layer_norm(rt, w, b, isize, eps, part, mean, scale);
    for (unsigned i = threadIdx.x; i < isize; i += BLOCK) index[(base + t) * isize + i] = to_e4m3((rt[i] - mean) * scale * w[i] + b[i]);
}

// Fourth launch: one thread for each token and cell, `span` cells a token. A token that sees
// more than `top_k` cells scores each: the sum over indexer heads of head * max(0, iq . key).
extern "C" __global__ void nattn_score(const float *iq, const float *head, const unsigned char *index, float *scores, unsigned iheads,
                                       unsigned isize, unsigned tokens, u64 base, unsigned span, unsigned top_k) {
    const u64 i = (u64) blockIdx.x * blockDim.x + threadIdx.x;
    const u64 t = i / span;
    const u64 s = i % span;
    if (t >= tokens || base + t + 1 <= top_k || s > base + t) return;
    const unsigned char *key = index + s * isize;
    const float *qt = iq + t * iheads * isize;
    float score = 0.0f;
    for (unsigned h = 0; h < iheads; ++h) {
        float acc = 0.0f;
        for (unsigned j = 0; j < isize; ++j) acc = __fmaf_rn(qt[h * isize + j], from_e4m3(key[j]), acc);
        score += head[t * iheads + h] * fmaxf(acc, 0.0f);
    }
    scores[t * span + s] = score;
}

// A score as an unsigned number that orders the same way; the two zeros are one value.
static __device__ __forceinline__ unsigned rank_key(float v) {
    const unsigned u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Fifth launch: one block a token. `selected` gets the cells the token attends, lowest first,
// and `count` how many: every cell up to `top_k`, else the `top_k` best scores with equal
// scores going to the lower cell.
extern "C" __global__ void nattn_select(const float *scores, unsigned *selected, unsigned *count, unsigned tokens, u64 base, unsigned span, unsigned top_k) {
    __shared__ unsigned part[BLOCK];
    const unsigned t = blockIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned len = (unsigned) (base + t + 1);
    unsigned *sel = selected + (u64) t * top_k;
    if (len <= top_k) {
        for (unsigned i = threadIdx.x; i < len; i += BLOCK) sel[i] = i;
        if (threadIdx.x == 0) count[t] = len;
        return;
    }
    const float *st = scores + (u64) t * span;
    // The top_k-th largest key, one bit at a time.
    unsigned bar = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned trial = bar | (1u << bit);
        unsigned n = 0;
        for (unsigned i = threadIdx.x; i < len; i += BLOCK) n += rank_key(st[i]) >= trial ? 1u : 0u;
        part[threadIdx.x] = n;
        __syncthreads();
        for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
            if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
            __syncthreads();
        }
        if (part[0] >= top_k) bar = trial;
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    // ponytail: one thread walks the cells in order; a prefix sum across the block if long
    // contexts show this in a profile.
    unsigned above = 0;
    for (unsigned i = 0; i < len; ++i) above += rank_key(st[i]) > bar ? 1u : 0u;
    unsigned ties = top_k - above, n = 0;
    for (unsigned i = 0; i < len && n < top_k; ++i) {
        const unsigned key = rank_key(st[i]);
        if (key > bar) sel[n++] = i;
        else if (key == bar && ties > 0) { sel[n++] = i; --ties; }
    }
    count[t] = n;
}

// Sixth launch: one block for each token and query head. Softmax of q . key / sqrt(head_size)
// over the selected cells (left in `probs`, `top_k` a head), then the weighted sum of values.
extern "C" __global__ void nattn_attend(const float *q, const unsigned short *keys, const unsigned short *values, const unsigned *selected,
                                        const unsigned *count, float *probs, float *out, unsigned heads, unsigned hs, unsigned tokens,
                                        unsigned top_k, float scale) {
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x / heads;
    const unsigned h = blockIdx.x % heads;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned n = count[t];
    const unsigned *sel = selected + (u64) t * top_k;
    const float *qh = q + ((u64) t * heads + h) * hs;
    float *p = probs + ((u64) t * heads + h) * top_k;
    float most = -3.0e38f;
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) {
        const unsigned short *key = keys + (u64) sel[i] * hs;
        float acc = 0.0f;
        for (unsigned j = 0; j < hs; ++j) acc = __fmaf_rn(qh[j], from_bf16(key[j]), acc);
        p[i] = acc * scale;
        most = fmaxf(most, p[i]);
    }
    most = block_max(most, part);
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) {
        p[i] = expf(p[i] - most);
        sum += p[i];
    }
    const float inv = 1.0f / block_sum(sum, part);
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) p[i] *= inv;
    __syncthreads();
    for (unsigned j = threadIdx.x; j < hs; j += BLOCK) {
        float acc = 0.0f;
        for (unsigned i = 0; i < n; ++i) acc = __fmaf_rn(p[i], from_bf16(values[(u64) sel[i] * hs + j]), acc);
        out[((u64) t * heads + h) * hs + j] = acc;
    }
}
