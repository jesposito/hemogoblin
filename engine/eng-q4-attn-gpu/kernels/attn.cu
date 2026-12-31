// Qwen4Exp attention steps that want a whole block: wide matrix rows and the masked, gated
// attention itself. The session launches blocks of 128 threads. Refresh with `make ptx`.

#include "weight.cuh"
#define TOP_DEVICE __device__
#include "top.h"

#define BLOCK 128u

// One row of w . x, the row cut into `split` (1 or 4) pieces, a warp each. Valid in every
// thread. `part` is shared, at least 4 floats. The same helper is in eng-q4-moe-gpu's kernels:
// weight.cuh is eng-gpu's and has no block-wide dot yet.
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

// Up to five matrices over each of `tokens` inputs in one launch, a block a row and token:
// y_i[t] = w_i . x[t]. Each output holds its matrix's rows token after token. A matrix with no
// rows is skipped.
extern "C" __global__ void rows5(const float *x, unsigned k, unsigned split, unsigned tokens,
                                 const void *w0, float *y0, unsigned n0, unsigned kind0,
                                 const void *w1, float *y1, unsigned n1, unsigned kind1,
                                 const void *w2, float *y2, unsigned n2, unsigned kind2,
                                 const void *w3, float *y3, unsigned n3, unsigned kind3,
                                 const void *w4, float *y4, unsigned n4, unsigned kind4) {
    __shared__ float part[4];
    const unsigned total = n0 + n1 + n2 + n3 + n4;
    if (blockDim.x != BLOCK || total == 0) return;
    const unsigned t = blockIdx.x / total;
    unsigned r = blockIdx.x % total;
    if (t >= tokens) return;
    const void *w = w0; float *y = y0; unsigned kind = kind0; unsigned n = n0;
    if (r >= n0) {
        r -= n0; w = w1; y = y1; kind = kind1; n = n1;
        if (r >= n1) {
            r -= n1; w = w2; y = y2; kind = kind2; n = n2;
            if (r >= n2) {
                r -= n2; w = w3; y = y3; kind = kind3; n = n3;
                if (r >= n3) {
                    r -= n3; w = w4; y = y4; kind = kind4; n = n4;
                }
            }
        }
    }
    const float v = row_dot(w, r * k, x + (unsigned long long) t * k, k, kind, split, part);
    if (threadIdx.x == 0) y[(unsigned long long) t * n + r] = v;
}

// Sum of one value a thread over the block, in every thread. `part` is shared, BLOCK floats.
static __device__ __forceinline__ float block_add(float v, float *part) {
    part[threadIdx.x] = v;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    const float total = part[0];
    __syncthreads();
    return total;
}

// Attention for one new token and head a block, then the head's gate. Token t of the `tokens`
// in this call sits at cache position pos0 + t and sees the positions up to its own:
// out[t][h] = sigmoid(gate[t][h]) * sum_p softmax_p(scale * q[t][h] . key[p]) * value[p].
// With `all` zero token t sees only the pools flagged in row t of `flags` (`stride` wide, one
// word a pool of `pool` positions) and the positions after its last whole pool.
// `probs` gets tokens * heads * (pos0 + tokens) floats; in `gates` a gate row follows each
// head's query row, 2 * heads rows a token.
extern "C" __global__ void attend(const float *q, const float *keys, const float *values, const unsigned *flags, const float *gates,
                                  float *probs, float *out, unsigned heads, unsigned kv_heads, unsigned d, unsigned pos0,
                                  unsigned tokens, float scale, unsigned all, unsigned stride, unsigned pool) {
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x / heads;
    const unsigned h = blockIdx.x % heads;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned seen = pos0 + t + 1;
    const unsigned *f = flags + (unsigned long long) t * stride;
    const unsigned whole = seen / pool * pool;
#define HIDDEN(i) (!all && (i) < whole && f[(i) / pool] == 0)
    const unsigned kv = kv_heads * d;
    const unsigned at = h / (heads / kv_heads) * d;
    const float *qh = q + (unsigned long long) blockIdx.x * d;
    float *p = probs + (unsigned long long) blockIdx.x * (pos0 + tokens);
    float most = -3.0e38f;
    for (unsigned i = threadIdx.x; i < seen; i += BLOCK) {
        if (HIDDEN(i)) continue;
        const float *key = keys + (unsigned long long) i * kv + at;
        float s = 0.0f;
        for (unsigned j = 0; j < d; ++j) s += qh[j] * key[j];
        s *= scale;
        p[i] = s;
        most = fmaxf(most, s);
    }
    part[threadIdx.x] = most;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] = fmaxf(part[threadIdx.x], part[threadIdx.x + half]);
        __syncthreads();
    }
    most = part[0];
    __syncthreads();
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < seen; i += BLOCK) {
        p[i] = HIDDEN(i) ? 0.0f : expf(p[i] - most);
        sum += p[i];
    }
    sum = block_add(sum, part);
    for (unsigned i = threadIdx.x; i < seen; i += BLOCK) p[i] /= sum;
    __syncthreads();
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) {
        float acc = 0.0f;
        for (unsigned i = 0; i < seen; ++i) {
            if (!HIDDEN(i)) acc += p[i] * values[(unsigned long long) i * kv + at + j];
        }
        const float gate = gates[((unsigned long long) t * 2 * heads + 2 * h + 1) * d + j];
        out[(unsigned long long) blockIdx.x * d + j] = acc / (1.0f + expf(-gate));
    }
}

// RMS norm and rotation for one token and head a block: head h of token t is read at row
// (t * heads + h) * stride of `x` and written at row (t * heads + h) * d of `out`, as
// x * w / sqrt(mean(x^2) + eps), its first `rope` channels then turned for position pos0 + t
// (pair j with j + rope / 2, by pos * step^j).
extern "C" __global__ void norm_rope(const float *x, const float *w, float *out, unsigned heads, unsigned d, unsigned stride,
                                     unsigned rope, unsigned pos0, unsigned tokens, float eps, float step) {
    const unsigned t = blockIdx.x / heads;
    if (t >= tokens) return;
    const float *in = x + (unsigned long long) blockIdx.x * stride;
    float *to = out + (unsigned long long) blockIdx.x * d;
    double sum = 0.0;
    for (unsigned i = 0; i < d; ++i) sum += (double) (in[i] * in[i]);
    const float scale = 1.0f / sqrtf((float) (sum / (double) d) + eps);
    const unsigned half = rope / 2;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        if (j >= rope) { to[j] = in[j] * scale * w[j]; continue; }
        if (j >= half) continue;
        float theta = (float) (pos0 + t);
        for (unsigned i = 0; i < j; ++i) theta *= step;
        const float a = in[j] * scale * w[j], b = in[j + half] * scale * w[j + half];
        const float c = cosf(theta), s = sinf(theta);
        to[j] = a * c - b * s;
        to[j + half] = a * s + b * c;
    }
}

// The pooled index key of each pool a token of this call completes, a block a token: the mean
// of the pool's raw keys, normed and turned for the pool's first position, written at the
// pool's last position in `pooled`. `raw` and `pooled` are one sequence's rows of `d`.
extern "C" __global__ void pool_keys(const float *raw, const float *w, float *pooled, unsigned d, unsigned pool, unsigned rope,
                                     unsigned pos0, unsigned tokens, float eps, float step) {
    const unsigned seen = pos0 + blockIdx.x + 1;
    if (blockIdx.x >= tokens || seen % pool != 0) return;
    const unsigned first = seen - pool;
    double sum = 0.0;
    for (unsigned i = 0; i < d; ++i) {
        float mean = 0.0f;
        for (unsigned m = 0; m < pool; ++m) mean += raw[(unsigned long long) (first + m) * d + i];
        mean /= (float) pool;
        sum += (double) (mean * mean);
    }
    const float scale = 1.0f / sqrtf((float) (sum / (double) d) + eps);
    const unsigned half = rope / 2;
    float *to = pooled + (unsigned long long) (seen - 1) * d;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        if (j >= half && j < rope) continue;
        float a = 0.0f, b = 0.0f;
        for (unsigned m = 0; m < pool; ++m) {
            a += raw[(unsigned long long) (first + m) * d + j];
            if (j < half) b += raw[(unsigned long long) (first + m) * d + j + half];
        }
        a = a / (float) pool * scale * w[j];
        if (j >= rope) { to[j] = a; continue; }
        b = b / (float) pool * scale * w[j + half];
        float theta = (float) first;
        for (unsigned i = 0; i < j; ++i) theta *= step;
        const float c = cosf(theta), s = sinf(theta);
        to[j] = a * c - b * s;
        to[j + half] = a * s + b * c;
    }
}

// Every whole pool's score for every token, a thread a (token, pool): the rectified dot of
// each indexer head's query with the pooled key, summed and scaled. Token t's scores are
// row t of `scores`, `stride` wide.
extern "C" __global__ void pool_scores_all(const float *iq, const float *pooled, float *scores, unsigned stride, unsigned heads, unsigned d,
                                           unsigned pool, unsigned pos0, unsigned tokens, float scale) {
    const unsigned long long id = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = (unsigned) (id / stride), p = (unsigned) (id % stride);
    if (t >= tokens || p >= (pos0 + t + 1) / pool) return;
    const float *key = pooled + ((unsigned long long) (p + 1) * pool - 1) * d;
    float score = 0.0f;
    for (unsigned h = 0; h < heads; ++h) {
        const float *q = iq + ((unsigned long long) t * heads + h) * d;
        float dot = 0.0f;
        for (unsigned j = 0; j < d; ++j) dot += q[j] * key[j];
        score += fmaxf(dot, 0.0f) * scale;
    }
    scores[(unsigned long long) t * stride + p] = score;
}

// A thread a token marks the pools the token sees: row t of `flags` gets 1 for each of the
// `limit` pools llama.cpp keeps of the token's scored pools, 0 for the rest. Row t of `heap`
// (`limit` words) is scratch.
// ponytail: serial heap per token, about one pass over the pools; a parallel selection would
// have to reproduce the heap's tie order.
extern "C" __global__ void keep_pools(const float *scores, unsigned *flags, unsigned *heap, unsigned stride, unsigned limit,
                                      unsigned pool, unsigned pos0, unsigned tokens) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens || limit == 0) return;
    const unsigned pools = (pos0 + t + 1) / pool;
    unsigned *f = flags + (unsigned long long) t * stride;
    unsigned *hp = heap + (unsigned long long) t * limit;
    if (pools <= limit) {
        for (unsigned p = 0; p < pools; ++p) f[p] = 1;
        return;
    }
    for (unsigned p = 0; p < pools; ++p) f[p] = 0;
    top_pools(scores + (unsigned long long) t * stride, hp, pools, limit);
    for (unsigned i = 0; i < limit; ++i) f[hp[i]] = 1;
}
