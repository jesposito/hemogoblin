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

// K, V and both index caches may store half precision. The projection
// and all arithmetic stay in float. Convert only at the cache boundary.
static __device__ __forceinline__ float cached(const float *p, unsigned long long i, unsigned packed16) {
    if (!packed16) return p[i];
    float v;
    unsigned short h = reinterpret_cast<const unsigned short *>(p)[i];
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

static __device__ __forceinline__ void store_cache(float *p, unsigned long long i, float v, unsigned packed16) {
    if (!packed16) { p[i] = v; return; }
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    reinterpret_cast<unsigned short *>(p)[i] = h;
}

extern "C" __global__ void narrow_cache(const float *src, float *v, float *raw, unsigned nv, unsigned nr) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nv) store_cache(v, i, src[i], 1);
    else if (i - nv < nr) store_cache(raw, i - nv, src[i], 1);
}

// One warp per token. The heap is dead after selection. Reuse it for
// visible pool indices in ascending position order, one entry per pool.
extern "C" __global__ void compact_pools(const unsigned *flags, unsigned *list, unsigned stride,
                                         unsigned limit, unsigned pos0, unsigned tokens) {
    const unsigned t = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (t >= tokens) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned count = (pos0 + t + 1) / 4;
    unsigned next = 0;
    for (unsigned start = 0; start < count; start += 32) {
        const unsigned i = start + lane;
        const bool visible = i < count && flags[(unsigned long long) t * stride + i];
        const unsigned group = __ballot_sync(0xffffffffu, visible);
        const unsigned rank = next + __popc(group & ((1u << lane) - 1));
        if (visible && rank < limit) list[(unsigned long long) t * limit + rank] = i;
        next += __popc(group);
    }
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
                                  unsigned tokens, float scale, unsigned all, unsigned stride, unsigned pool, unsigned pitch, unsigned packed16, const unsigned *list, unsigned kept) {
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
    const unsigned *selected = list + (unsigned long long) t * kept;
    const unsigned visible = kept ? kept * 4 + seen - whole : seen;
    for (unsigned rank = threadIdx.x; rank < visible; rank += BLOCK) {
        const unsigned i = kept ? (rank < kept * 4 ? 4 * selected[rank / 4] + rank % 4 : whole + rank % 4) : rank;
        if (!kept && HIDDEN(i)) continue;
        // Each lane scores a different position. Store K by channel so
        // adjacent lanes can read consecutive positions. Keep the serial
        // dot order and leave V in position order for the sum below.
        float s = 0.0f;
        if (pitch) {
            const unsigned offset = at * pitch + i;
            #pragma unroll 8
            for (unsigned j = 0; j < d; ++j) s += qh[j] * cached(keys, offset + j * pitch, packed16);
        } else {
            const float *key = keys + (unsigned long long) i * kv + at;
            for (unsigned j = 0; j < d; ++j) s += qh[j] * key[j];
        }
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
        if (kept) {
            // Preserve the original order within and across pools. Do not
            // load masked values, even if their probability would be zero.
            #pragma unroll 2
            for (unsigned r = 0; r < kept; ++r) {
                const unsigned base = 4 * selected[r];
                #pragma unroll
                for (unsigned k = 0; k < 4; ++k) {
                    const unsigned i = base + k;
                    acc += p[i] * cached(values, i * kv + at + j, packed16);
                }
            }
            for (unsigned i = whole; i < seen; ++i) acc += p[i] * cached(values, i * kv + at + j, packed16);
        } else if (all && pitch) {
            #pragma unroll 8
            for (unsigned i = 0; i < seen; ++i) acc += p[i] * cached(values, i * kv + at + j, packed16);
        } else {
            for (unsigned i = 0; i < seen; ++i) {
                if (!HIDDEN(i)) acc += p[i] * cached(values, i * kv + at + j, packed16);
            }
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
                                     unsigned rope, unsigned pos0, unsigned tokens, float eps, float step, unsigned pitch, unsigned packed16) {
    const unsigned t = blockIdx.x / heads;
    if (t >= tokens) return;
    const float *in = x + (unsigned long long) blockIdx.x * stride;
    const unsigned step_out = pitch ? pitch : 1;
    const unsigned start = pitch ? (blockIdx.x % heads) * d * pitch + pos0 + t : blockIdx.x * d;
    double sum = 0.0;
    for (unsigned i = 0; i < d; ++i) sum += (double) (in[i] * in[i]);
    const float scale = 1.0f / sqrtf((float) (sum / (double) d) + eps);
    const unsigned half = rope / 2;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        if (j >= rope) { store_cache(out, start + j * step_out, in[j] * scale * w[j], packed16); continue; }
        if (j >= half) continue;
        float theta = (float) (pos0 + t);
        for (unsigned i = 0; i < j; ++i) theta *= step;
        const float a = in[j] * scale * w[j], b = in[j + half] * scale * w[j + half];
        const float c = cosf(theta), s = sinf(theta);
        store_cache(out, start + j * step_out, a * c - b * s, packed16);
        store_cache(out, start + (j + half) * step_out, a * s + b * c, packed16);
    }
}

// Split the sum of squares across four warps in fast mode, added as `Sum`.
template <typename Sum>
static __device__ __forceinline__ void norm_fast_row(unsigned row, const float *x, const float *w, float *out, unsigned heads, unsigned d, unsigned stride,
                                     unsigned rope, unsigned pos0, unsigned tokens, float eps, float step, unsigned pitch, unsigned packed16) {
    const unsigned t = row / heads;
    if (t >= tokens) return;
    const float *in = x + (unsigned long long) row * stride;
    const unsigned step_out = pitch ? pitch : 1;
    const unsigned start = pitch ? (row % heads) * d * pitch + pos0 + t : row * d;
    Sum sum = 0;
    for (unsigned i = threadIdx.x; i < d; i += BLOCK) sum += (Sum) (in[i] * in[i]);
    #pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, delta);
    __shared__ Sum partial[4];
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    const float scale = 1.0f / sqrtf((float) (sum / (Sum) d) + eps);
    const unsigned half = rope / 2;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        if (j >= rope) { store_cache(out, start + j * step_out, in[j] * scale * w[j], packed16); continue; }
        if (j >= half) continue;
        float theta = (float) (pos0 + t);
        for (unsigned i = 0; i < j; ++i) theta *= step;
        const float a = in[j] * scale * w[j], b = in[j + half] * scale * w[j + half];
        const float c = cosf(theta), s = sinf(theta);
        store_cache(out, start + j * step_out, a * c - b * s, packed16);
        store_cache(out, start + (j + half) * step_out, a * s + b * c, packed16);
    }
}

extern "C" __global__ void norm_fast(const float *x, const float *w, float *out, unsigned heads, unsigned d, unsigned stride,
                                     unsigned rope, unsigned pos0, unsigned tokens, float eps, float step, unsigned pitch, unsigned packed16) {
    norm_fast_row<double>(blockIdx.x, x, w, out, heads, d, stride, rope, pos0, tokens, eps, step, pitch, packed16);
}

// The same for indexed attention, added as floats. Dense attention keeps norm_fast, whose bits
// its recorded step repeats.
extern "C" __global__ void norm_float(const float *x, const float *w, float *out, unsigned heads, unsigned d, unsigned stride,
                                      unsigned rope, unsigned pos0, unsigned tokens, float eps, float step, unsigned pitch, unsigned packed16) {
    norm_fast_row<float>(blockIdx.x, x, w, out, heads, d, stride, rope, pos0, tokens, eps, step, pitch, packed16);
}

// One dense step. The current token and position arrive before replay.
// V occupies the attention output buffer until this launch stores the row.
static __device__ __forceinline__ void step_store(const float *q, const float *k, const float *v,
        const float *qw, const float *kw, float *queries, float *keys, float *values,
        const unsigned *cursor, unsigned capacity, unsigned heads, unsigned banks,
        unsigned rope, float eps, float step, unsigned packed16) {
    const unsigned pos = *cursor, row = blockIdx.x;
    if (pos >= capacity) return;
    if (row < heads) {
        norm_fast_row<double>(row, q, qw, queries, heads, 256, 512, rope, pos, 1, eps, step, 0, 0);
    } else {
        const unsigned start = pos * banks * 256;
        const unsigned bank = row - heads;
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x)
            store_cache(values, start + bank * 256 + i, v[bank * 256 + i], packed16);
        float *dst = packed16 ? reinterpret_cast<float *>(reinterpret_cast<unsigned short *>(keys) + start) : keys + start;
        norm_fast_row<double>(bank, k, kw, dst, banks, 256, 256, rope, pos, 1, eps, step, 0, packed16);
    }
}

#define STEP_STORE(NAME, PACKED) \
extern "C" __global__ void NAME(const float *q, const float *k, const float *v, \
        const float *qw, const float *kw, float *queries, float *keys, float *values, \
        const unsigned *cursor, unsigned capacity, unsigned heads, unsigned banks, \
        unsigned rope, float eps, float step) { \
    step_store(q, k, v, qw, kw, queries, keys, values, cursor, capacity, heads, banks, rope, eps, step, PACKED); \
}
STEP_STORE(dense_step_store, 0)
STEP_STORE(half_step_store, 1)

// The pooled index key of each pool a token of this call completes, a block a token: the mean
// of the pool's raw keys, normed and turned for the pool's first position, written at the
// pool's dense slot in `pooled`. Only complete pools occupy slots.
extern "C" __global__ void pool_keys(const float *raw, const float *w, float *pooled, unsigned d, unsigned pool, unsigned rope,
                                     unsigned pos0, unsigned tokens, float eps, float step, unsigned packed16) {
    const unsigned seen = pos0 + blockIdx.x + 1;
    if (blockIdx.x >= tokens || seen % pool != 0) return;
    const unsigned first = seen - pool;
    double sum = 0.0;
    for (unsigned i = 0; i < d; ++i) {
        float mean = 0.0f;
        for (unsigned m = 0; m < pool; ++m) mean += cached(raw, (first + m) * d + i, packed16);
        mean /= (float) pool;
        sum += (double) (mean * mean);
    }
    const float scale = 1.0f / sqrtf((float) (sum / (double) d) + eps);
    const unsigned half = rope / 2;
    const unsigned start = (seen / pool - 1) * d;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        if (j >= half && j < rope) continue;
        float a = 0.0f, b = 0.0f;
        for (unsigned m = 0; m < pool; ++m) {
            a += cached(raw, (first + m) * d + j, packed16);
            if (j < half) b += cached(raw, (first + m) * d + j + half, packed16);
        }
        a = a / (float) pool * scale * w[j];
        if (j >= rope) { store_cache(pooled, start + j, a, packed16); continue; }
        b = b / (float) pool * scale * w[j + half];
        float theta = (float) first;
        for (unsigned i = 0; i < j; ++i) theta *= step;
        const float c = cosf(theta), s = sinf(theta);
        store_cache(pooled, start + j, a * c - b * s, packed16);
        store_cache(pooled, start + j + half, a * s + b * c, packed16);
    }
}

// `pool_keys` with the sum of squares split over the block's threads and added as floats.
extern "C" __global__ void pool_keys_fast(const float *raw, const float *w, float *pooled, unsigned d, unsigned pool, unsigned rope,
                                          unsigned pos0, unsigned tokens, float eps, float step, unsigned packed16) {
    const unsigned seen = pos0 + blockIdx.x + 1;
    if (blockIdx.x >= tokens || seen % pool != 0) return;
    const unsigned first = seen - pool, half = rope / 2, start = (seen / pool - 1) * d;
    __shared__ float mean[256], part[BLOCK];
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) {
        float a = 0.0f;
        for (unsigned m = 0; m < pool; ++m) a += cached(raw, (first + m) * d + j, packed16);
        a /= (float) pool;
        mean[j] = a;
        sum += a * a;
    }
    sum = block_add(sum, part);
    __syncthreads();
    const float scale = 1.0f / sqrtf(sum / (float) d + eps);
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) {
        if (j >= rope) { store_cache(pooled, start + j, mean[j] * scale * w[j], packed16); continue; }
        if (j >= half) continue;
        float theta = (float) first;
        for (unsigned i = 0; i < j; ++i) theta *= step;
        const float a = mean[j] * scale * w[j], b = mean[j + half] * scale * w[j + half];
        const float c = cosf(theta), s = sinf(theta);
        store_cache(pooled, start + j, a * c - b * s, packed16);
        store_cache(pooled, start + j + half, a * s + b * c, packed16);
    }
}

// Every whole pool's score for every token, a thread a (token, pool): the rectified dot of
// each indexer head's query with the pooled key, summed and scaled. Token t's scores are
// row t of `scores`, `stride` wide.
extern "C" __global__ void pool_scores_all(const float *iq, const float *pooled, float *scores, unsigned stride, unsigned heads, unsigned d,
                                           unsigned pool, unsigned pos0, unsigned tokens, float scale, unsigned packed16) {
    const unsigned long long id = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = (unsigned) (id / stride), p = (unsigned) (id % stride);
    if (t >= tokens || p >= (pos0 + t + 1) / pool) return;

    float score = 0.0f;
    for (unsigned h = 0; h < heads; ++h) {
        const float *q = iq + ((unsigned long long) t * heads + h) * d;
        float dot = 0.0f;
        for (unsigned j = 0; j < d; ++j) dot += q[j] * cached(pooled, p * d + j, packed16);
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

// Scores are sums of nonnegative terms. For these floats the bit pattern
// sorts like the value. Find the largest pattern reached by at least
// limit pools, then fall back to the reference heap if a tie spans it.
static __device__ __forceinline__ unsigned warp_count(unsigned n) {
    #pragma unroll
    for (unsigned bit = 16; bit; bit >>= 1) n += __shfl_xor_sync(0xffffffffu, n, bit);
    return n;
}

extern "C" __global__ void threshold_pools(const float *scores, unsigned *flags, unsigned *heap, unsigned stride, unsigned limit,
                                           unsigned pool, unsigned pos0, unsigned tokens) {
    const unsigned t = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (t >= tokens || !limit) return;
    const unsigned n = (pos0 + t + 1) / pool, lane = threadIdx.x & 31;
    const float *row = scores + (unsigned long long)t * stride;
    unsigned *dst = flags + (unsigned long long)t * stride;
    if (n <= limit) {
        for (unsigned i = lane; i < n; i += 32) dst[i] = 1;
        return;
    }
    unsigned code[32];
    #pragma unroll
    for (unsigned j = 0; j < 32; ++j) {
        unsigned i = lane + j * 32;
        code[j] = i < n ? __float_as_uint(row[i]) : 0;
    }
    unsigned cutoff = 0, count = n;
    for (unsigned bit = 1u << 30; bit; bit >>= 1) {
        const unsigned candidate = cutoff | bit;
        unsigned hits = 0;
        #pragma unroll
        for (unsigned j = 0; j < 32; ++j) hits += code[j] >= candidate;
        for (unsigned i = lane + 1024; i < n; i += 32) hits += __float_as_uint(row[i]) >= candidate;
        hits = warp_count(hits);
        if (hits >= limit) {
            cutoff = candidate;
            count = hits;
            if (hits == limit) break;
        }
    }
    if (count == limit) {
        for (unsigned i = lane; i < n; i += 32) dst[i] = __float_as_uint(row[i]) >= cutoff;
        return;
    }
    // Zero scores and repeated scores at the boundary must keep the
    // heap's original survivors, including their non-stable tie order.
    for (unsigned i = lane; i < n; i += 32) dst[i] = 0;
    __syncwarp();
    if (lane == 0) {
        unsigned *hp = heap + (unsigned long long)t * limit;
        top_pools(row, hp, n, limit);
        for (unsigned j = 0; j < limit; ++j) dst[hp[j]] = 1;
    }
}

// Pack one live prefix into reusable scratch, or scatter it into a new
// capacity. Copy the stored integers directly, including signed zeros and
// NaN payloads. The last pool is present only when all its rows exist.
template <typename T>
static __device__ void copy_prefix(T *k, T *v, T *raw, T *pool, T *scratch,
        unsigned long long slot, unsigned capacity, unsigned kv, unsigned index,
        unsigned n, unsigned long long first, unsigned j, unsigned pitched, unsigned restore) {
    unsigned long long at = first + j;
    const unsigned span = n * kv;
    T *p;
    if (at < span) {
        const unsigned i = (unsigned)at;
        const unsigned pos = pitched ? i / n * capacity + i % n : i;
        p = k + slot * capacity * kv + pos;
    } else if ((at -= span) < span) {
        p = v + slot * capacity * kv + at;
    } else if ((at -= span) < n * index) {
        p = raw + slot * capacity * index + at;
    } else {
        p = pool + slot * (capacity / 4) * index + (at - n * index);
    }
    if (restore) *p = scratch[j];
    else scratch[j] = *p;
}

extern "C" __global__ void transfer_prefix(void *k, void *v, void *raw, void *pool, void *scratch,
        unsigned long long slot, unsigned capacity, unsigned kv, unsigned index,
        unsigned n, unsigned long long first, unsigned count, unsigned pitched,
        unsigned packed16, unsigned restore) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    if (packed16)
        copy_prefix((unsigned short *)k, (unsigned short *)v, (unsigned short *)raw,
                    (unsigned short *)pool, (unsigned short *)scratch,
                    slot, capacity, kv, index, n, first, j, pitched, restore);
    else
        copy_prefix((unsigned *)k, (unsigned *)v, (unsigned *)raw,
                    (unsigned *)pool, (unsigned *)scratch,
                    slot, capacity, kv, index, n, first, j, pitched, restore);
}

// Transpose one tile of pool keys and reuse it across eight causal
// queries. Each lane keeps the original left-to-right sums for a pool.
extern "C" __global__ void pool_scores_tile(const float *iq, const float *pooled,
        float *scores, U stride, U pos, U count, float scale, U half) {
    const U np = (pos+count)/4, tiles = (np+31)/32;
    const U t0 = blockIdx.x/tiles*8, p0 = blockIdx.x%tiles*32;
    if (p0 >= (pos+min(t0+8,count))/4) return;
    const U lane=threadIdx.x%32, warp=threadIdx.x/32;
    __shared__ float key[128][33], q[8][4][128];
    #pragma unroll
    for (U b=0;b<8;++b) {
        U i=4*b+warp;
        #pragma unroll
        for (U j=lane;j<128;j+=32) {
            key[j][i]=p0+i<np ? cached(pooled,(p0+i)*128+j,half) : 0.f;
        }
    }
    #pragma unroll
    for (U b=0;b<8;++b) {
        #pragma unroll
        for (U h=0;h<4;++h) {
            q[b][h][threadIdx.x]=t0+b<count ? iq[((t0+b)*4+h)*128+threadIdx.x] : 0.f;
        }
    }
    __syncthreads();
    const U p=p0+lane;
    float dot[2][4]={};
    #pragma unroll 8
    for (U j=0;j<128;++j) {
        const float x=key[j][lane];
        #pragma unroll
        for (U a=0;a<2;++a) {
            #pragma unroll
            for(U h=0;h<4;++h) dot[a][h]+=x*q[a*4+warp][h][j];
        }
    }
    #pragma unroll
    for (U a=0;a<2;++a) {
        U t=t0+4*a+warp;
        float score=0.f;
        #pragma unroll
        for(U h=0;h<4;++h) score+=fmaxf(dot[a][h],0.f)*scale;
        if(t<count && p<(pos+t+1)/4) scores[t*stride+p]=score;
    }
}

// Four adjacent rows share each activation read. Retain the four
// independent quarter-row reductions used by batched_rows.
extern "C" __global__ void index_bf16(const unsigned short *w, const float *x,
        float *y, U rows) {
    const U tid=threadIdx.x, warp=tid/32, lane=tid%32;
    const U first=blockIdx.x%(rows/4)*4, t=blockIdx.x/(rows/4)*8;
    float dot[4][8]={};
    #pragma unroll 4
    for(U j=0;j<512;j+=32) {
        const U at=warp*512+j+lane;
        float a[8];
        #pragma unroll
        for(U i=0;i<8;++i) a[i]=x[(t+i)*2048+at];
        #pragma unroll
        for(U r=0;r<4;++r) {
            float b=__uint_as_float(U(w[(first+r)*2048+at])<<16);
            #pragma unroll
            for(U i=0;i<8;++i) dot[r][i]=__fmaf_rn(b,a[i],dot[r][i]);
        }
    }
    __shared__ float partial[4][32];
    #pragma unroll
    for(int r=0;r<4;++r) {
        #pragma unroll
        for(int i=0;i<8;++i) {
            const float v=finish_dot(dot[r][i]);
            if (!lane) partial[warp][i*4+r]=v;
        }
    }
    __syncthreads();
    if (tid<32) y[(t+tid/4)*rows+first+tid%4]=partial[0][tid]+partial[1][tid]+partial[2][tid]+partial[3][tid];
}
// One query, four warps. Scores are nonnegative. Refine a prefix of
// the descending 512th score, stopping as soon as its bucket and all
// larger scores give exactly 512. The last digit overlaps the previous
// one because a positive float has 31 non-sign bits.
static __device__ __forceinline__ void select_query(const float *scores, U *flags, U *list, U n) {
    __shared__ U bins[8][128];
    __shared__ U scan[4], cut, remaining;
    __shared__ U masks[512], scratch[512];
    const U t = threadIdx.x, lane = t % 32, warp = t / 32;
    if (t == 0) { cut = 0; remaining = 512; }
    __syncthreads();
    U mask = 0;
    for (int step = 0; step < 5; ++step) {
        const int shift = step < 4 ? 24 - step * 7 : 0;
        const U prefix = cut, goal = remaining;
        #pragma unroll
        for (U b = 0; b < 8; ++b) bins[b][t] = 0;
        __syncthreads();
        #pragma unroll 4
        for (U i = t; i < n; i += BLOCK) {
            const U key = __float_as_uint(scores[i]);
            if ((key & mask) == prefix)
                atomicAdd(&bins[t % 8][(key >> shift) & 127], 1u);
        }
        __syncthreads();
        U count = 0;
        #pragma unroll
        for (U b = 0; b < 8; ++b) count += bins[b][127 - t];
        U end = count;
        #pragma unroll
        for (U d = 1; d < 32; d *= 2) {
            U v = __shfl_up_sync(0xffffffffu,end,d);
            if (lane >= d) end += v;
        }
        if (lane == 31) scan[warp] = end;
        __syncthreads();
        #pragma unroll
        for (U w = 0; w < 3; ++w) if (warp > w) end += scan[w];
        if (end >= goal && end - count < goal) {
            cut = prefix | ((127 - t) << shift);
            remaining = end == goal ? 0 : goal - (end - count);
        }
        mask = ~0u << shift;
        __syncthreads();
        if (remaining == 0) break;
    }

    // A tie spans the boundary. Preserve the same survivors as the
    // CPU heap, including ties among zero scores.
    const bool tie = remaining != 0;
    if (tie) {
        for (U i = t; i < n; i += BLOCK) flags[i] = 0;
        if (t == 0) top_pools(scores, scratch, n, 512);
        __syncthreads();
        #pragma unroll
        for (U i = t; i < 512; i += BLOCK) flags[scratch[i]] = 1;
        __syncthreads();
    }
    // Each warp owns a consecutive quarter. Count the survivors once,
    // then consume its ballot masks in position order.
    const U part = (n+127) / 128;
    U total = 0;
    for (U j = 0; j < part; ++j) {
        const U q = warp*part+j, i = 32*q+lane;
        const bool yes = i < n && (tie ? flags[i] != 0 : __float_as_uint(scores[i]) >= cut);
        if (i < n && !tie) flags[i] = yes;
        const U bits = __ballot_sync(0xffffffffu, yes);
        if (!lane) masks[q] = bits;
        total += __popc(bits);
    }
    if (!lane) scan[warp] = total;
    __syncthreads();
    U at = 0;
    #pragma unroll
    for (U w = 0; w < 3; ++w) if (warp > w) at += scan[w];
    for (U j = 0; j < part; ++j) {
        const U q = warp*part+j, bits = masks[q];
        if (bits & (1u << lane)) {
            const U rank = at + __popc(bits & ((1u << lane)-1));
            if (rank < 512) list[rank] = 32*q+lane;
        }
        at += __popc(bits);
    }
}
extern "C" __global__ void select_one(const float *scores, U *flags, U *list, U n) {
    select_query(scores, flags, list, n);
}
extern "C" __global__ void select_rows(const float *scores, U *flags, U *list, U stride, U pos0) {
    const U t = blockIdx.x, n = (pos0+t+1)/4;
    select_query(scores+t*stride, flags+t*stride, list+t*512, n);
}
// Split only the independent work. Keep the original dot, softmax
// lane assignment, block reduction tree and position order in PV.
// One token, sixteen query heads, two KV heads, d = 256.
static __device__ __forceinline__ U cell(const U *list, U rank, U seen, U kept) {
    if (!kept) return rank;
    return rank < kept*4 ? 4*list[rank/4]+rank%4 : (seen & ~3u)+rank%4;
}

extern "C" __global__ void step_dot(const float *q, const float *k, float *prob, const U *list,
        U seen, U kept, U cols, U pitch, U half) {
    const U rank = (blockIdx.x % cols)*BLOCK + threadIdx.x;
    const U width = kept ? kept*4 + seen%4 : seen;
    if (rank >= width) return;
    const U h = blockIdx.x / cols;
    const U i = cell(list,rank,seen,kept);
    const U at = h/8*256*pitch+i;
    float s = 0.f;
    #pragma unroll 16
    for (U j=0; j<256; ++j) s += q[h*256+j]*cached(k,at+j*pitch,half);
    prob[h*seen+i] = s*(1.f/16);
}

extern "C" __global__ void step_softmax(float *prob, const U *list, const U *flags, U seen, U kept) {
    __shared__ float part[BLOCK];
    const U t = threadIdx.x, width = kept ? kept*4+seen%4 : seen;
    float *p = prob + blockIdx.x*seen;
    float most = -3.0e38f;
    #pragma unroll 4
    for (U rank=t; rank<width; rank+=BLOCK) most = fmaxf(most,p[cell(list,rank,seen,kept)]);
    part[t] = most;
    __syncthreads();
    for (U d=BLOCK/2; d>0; d/=2) {
        if (t<d) part[t] = fmaxf(part[t],part[t+d]);
        __syncthreads();
    }
    most = part[0];
    __syncthreads();
    const U whole = seen & ~3u;
    float sum = 0.f;
    #pragma unroll 8
    for (U i=t; i<seen; i+=BLOCK) {
        if (!kept || i>=whole || flags[i/4]) {
            const float v = expf(p[i]-most);
            p[i] = v;
            sum += v;
        }
    }
    sum = block_add(sum,part);
    #pragma unroll 4
    for (U rank=t; rank<width; rank+=BLOCK) {
        const U i=cell(list,rank,seen,kept);
        p[i] /= sum;
    }
}

// A block gathers products for 16 channels. Only the final addition
// chain is serial. Tile boundaries change neither grouping nor order.
extern "C" __global__ void step_values(const float *prob, const float *values, const float *gates,
        float *out, const U *list, U seen, U kept, U half) {
    __shared__ float tmp[128][16];
    const U t=threadIdx.x, h=blockIdx.x/16, col=blockIdx.x%16*16+t%16;
    const U width=kept ? kept*4+seen%4 : seen;
    const U at=h/8*256+col;
    const float *p=prob+h*seen;
    float sum=0.f;
    for (U start=0; start<width; start+=128) {
        #pragma unroll
        for (U j=0;j<128;j+=8) {
            const U rank=start+j+t/16;
            float v=0.f;
            if (rank<width) {
                const U i=cell(list,rank,seen,kept);
                v=p[i]*cached(values,i*512+at,half);
            }
            tmp[j+t/16][t%16]=v;
        }
        __syncthreads();
        if (t<16) {
            #pragma unroll
            for (U j=0;j<128;++j) sum += tmp[j][t];
        }
        __syncthreads();
    }
    if (t<16) out[h*256+col] = sum/(1.f+expf(-gates[(h*2+1)*256+col]));
}
