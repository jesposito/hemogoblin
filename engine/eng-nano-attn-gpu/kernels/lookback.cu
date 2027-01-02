// Nano's look back over the stored cells, spread over the card: the same floats as nattn_score,
// nattn_select and nattn_attend of nanoattn.cu, which stay as the reference and for other shapes.
// Every sum adds its terms in the order those kernels do. Needs 4 indexer heads, heads in fours of
// 256 values each, an indexer size in sixteens and at most 2,048 chosen cells. Refresh the embedded PTX with `make lookback`.

#define BLOCK 128u

typedef unsigned long long u64;

static __device__ __forceinline__ float from_bf16(unsigned b) { return __uint_as_float(b << 16); }

// FP8 E4M3 as nanoattn.cu's from_e4m3 reads it, without a conversion.
static __device__ __forceinline__ float from_e4m3(unsigned v) {
    const unsigned low = v & 127u;
    if (low == 127u) return 0.0f;
    const float x = low < 8u ? __uint_as_float(0x3c800000u + (low << 20)) - 0.015625f : __uint_as_float(0x3c000000u + (low << 20));
    return __uint_as_float(__float_as_uint(x) | ((v & 128u) << 24));
}

// Scores the cells of tokens that see more than `top_k`: a thread for each token and cell.
extern "C" __global__ void look_score(const float4 *iq, const float *head, const uint4 *index, float *scores, unsigned isize, unsigned tokens,
                                      u64 base, unsigned span, unsigned top_k) {
    const u64 i = (u64) blockIdx.x * BLOCK + threadIdx.x;
    const u64 t = i / span, s = i % span;
    if (t >= tokens || base + t + 1 <= top_k || s > base + t) return;
    const uint4 *key = index + s * (isize / 16);
    const float4 *qt = iq + t * isize;
    float acc[4] = {};
    #pragma unroll 2
    for (unsigned j = 0; j < isize / 16; ++j) {
        const uint4 k = key[j];
        float4 q[4][4];
        #pragma unroll
        for (unsigned h = 0; h < 4; ++h)
            #pragma unroll
            for (unsigned a = 0; a < 4; ++a) q[h][a] = qt[h * (isize / 4) + 4 * j + a];
        #pragma unroll
        for (unsigned a = 0; a < 4; ++a) {
            const unsigned w = (&k.x)[a];
            #pragma unroll
            for (unsigned b = 0; b < 4; ++b) {
                const float v = from_e4m3((w >> (8 * b)) & 255u);
                #pragma unroll
                for (unsigned h = 0; h < 4; ++h) acc[h] = __fmaf_rn((&q[h][a].x)[b], v, acc[h]);
            }
        }
    }
    float score = 0.0f;
    #pragma unroll
    for (unsigned h = 0; h < 4; ++h) score += head[t * 4 + h] * fmaxf(acc[h], 0.0f);
    scores[t * span + s] = score;
}

// A score as an unsigned number that orders the same way; the two zeros are one value.
static __device__ __forceinline__ unsigned rank_key(float v) {
    const unsigned u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The cells each token attends, lowest first: all up to `top_k`, else the `top_k` best scores,
// equal scores going to the lower cell. One block a token.
extern "C" __global__ void look_select(const float *scores, unsigned *selected, unsigned *count, unsigned tokens, u64 base, unsigned span, unsigned top_k) {
    __shared__ unsigned bins[256], big[BLOCK], tied[BLOCK];
    const unsigned t = blockIdx.x, me = threadIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned len = (unsigned) (base + t + 1);
    unsigned *sel = selected + (u64) t * top_k;
    if (len <= top_k) {
        for (unsigned i = me; i < len; i += BLOCK) sel[i] = i;
        if (me == 0) count[t] = len;
        return;
    }
    const float *st = scores + (u64) t * span;
    // The top_k-th largest key, a byte at a time from the top; `above` counts the keys over it.
    unsigned bar = 0, above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        bins[me] = bins[me + BLOCK] = 0;
        __syncthreads();
        #pragma unroll 8
        for (unsigned i = me; i < len; i += BLOCK) {
            const unsigned key = rank_key(st[i]);
            if (shift == 24 || ((key ^ bar) >> (shift + 8)) == 0) atomicAdd(&bins[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        unsigned bin = 255;
        while (bin > 0 && above + bins[bin] < top_k) above += bins[bin--];
        bar |= bin << shift;
        __syncthreads();
    }
    // Each thread takes neighbouring cells, so that what the threads before it chose is a sum.
    const unsigned each = (len + BLOCK - 1) / BLOCK, first = me * each, last = first + each < len ? first + each : len;
    unsigned over = 0, equal = 0;
    #pragma unroll 8
    for (unsigned i = first; i < last; ++i) {
        const unsigned key = rank_key(st[i]);
        over += key > bar;
        equal += key == bar;
    }
    big[me] = over;
    tied[me] = equal;
    __syncthreads();
    unsigned at = 0, used = 0;
    for (unsigned i = 0; i < me; ++i) { at += big[i]; used += tied[i]; }
    const unsigned ties = top_k - above;
    if (used > ties) used = ties;
    at += used;
    #pragma unroll 8
    for (unsigned i = first; i < last; ++i) {
        const unsigned key = rank_key(st[i]);
        if (key > bar) sel[at++] = i;
        else if (key == bar && used < ties) { sel[at++] = i; ++used; }
    }
    if (me == 0) count[t] = top_k;
}

// q . key * scale for every token, head and chosen cell, into `probs`: a thread takes one cell for
// four heads. `span` is the most cells a token of the call attends.
extern "C" __global__ void look_dots(const float4 *q, const uint4 *keys, const unsigned *selected, const unsigned *count, float *probs,
                                     unsigned heads, unsigned hs, unsigned tokens, unsigned top_k, unsigned span, float scale) {
    const u64 i = (u64) blockIdx.x * BLOCK + threadIdx.x;
    const unsigned fours = heads / 4;
    const unsigned s = (unsigned) (i % span), g = (unsigned) (i / span % fours);
    const u64 t = i / span / fours;
    if (t >= tokens || s >= count[t]) return;
    const uint4 *key = keys + (u64) selected[t * top_k + s] * (hs / 8);
    const float4 *qg = q + (t * heads + 4 * g) * (hs / 4);
    float acc[4] = {};
    for (unsigned j = 0; j < hs / 16; ++j) {
        const uint4 k[2] = {key[2 * j], key[2 * j + 1]};
        float4 x[4][4];
        #pragma unroll
        for (unsigned h = 0; h < 4; ++h)
            #pragma unroll
            for (unsigned a = 0; a < 4; ++a) x[h][a] = qg[h * (hs / 4) + 4 * j + a];
        #pragma unroll
        for (unsigned a = 0; a < 16; ++a) {
            const unsigned w = (&k[a / 8].x)[a / 2 % 4];
            const float v = __uint_as_float(a % 2 ? w & 0xffff0000u : w << 16);
            #pragma unroll
            for (unsigned h = 0; h < 4; ++h) acc[h] = __fmaf_rn((&x[h][a / 4].x)[a % 4], v, acc[h]);
        }
    }
    #pragma unroll
    for (unsigned h = 0; h < 4; ++h) probs[(t * heads + 4 * g + h) * top_k + s] = acc[h] * scale;
}

static __device__ __forceinline__ float over_block(float v, float *part, bool most) {
    part[threadIdx.x] = v;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) {
            const float a = part[threadIdx.x], b = part[threadIdx.x + half];
            part[threadIdx.x] = most ? fmaxf(a, b) : a + b;
        }
        __syncthreads();
    }
    v = part[0];
    __syncthreads();
    return v;
}

#define HELD 2048u
#define AHEAD 32u

// The softmax of look_dots' rows, left in `probs`, and the weighted sum of values. One block for
// each token and head; a thread adds up two neighbouring channels, its next cells loading meanwhile.
extern "C" __global__ void look_blend(const unsigned *values, const unsigned *selected, const unsigned *count, float *probs, float *out,
                                      unsigned heads, unsigned hs, unsigned tokens, unsigned top_k) {
    __shared__ float part[BLOCK], weight[HELD];
    __shared__ unsigned cell[HELD];
    const unsigned t = blockIdx.x / heads, h = blockIdx.x % heads, me = threadIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned n = count[t];
    const unsigned *sel = selected + (u64) t * top_k;
    float *p = probs + ((u64) t * heads + h) * top_k;
    float most = -3.0e38f;
    #pragma unroll 8
    for (unsigned i = me; i < n; i += BLOCK) most = fmaxf(most, p[i]);
    most = over_block(most, part, true);
    float sum = 0.0f;
    for (unsigned i = me; i < n; i += BLOCK) {
        const float e = expf(p[i] - most);
        p[i] = e;
        sum += e;
    }
    const float inv = 1.0f / over_block(sum, part, false);
    for (unsigned i = me; i < n; i += BLOCK) p[i] *= inv;
    __syncthreads();
    #pragma unroll 8
    for (unsigned i = me; i < n; i += BLOCK) { weight[i] = p[i]; cell[i] = sel[i]; }
    __syncthreads();
    float lo = 0.0f, hi = 0.0f;
    unsigned now[AHEAD], next[AHEAD];
    #pragma unroll
    for (unsigned k = 0; k < AHEAD; ++k) now[k] = values[(u64) cell[k < n ? k : n - 1] * (hs / 2) + me];
    for (unsigned i = 0; i < n; i += AHEAD) {
        #pragma unroll
        for (unsigned k = 0; k < AHEAD; ++k) next[k] = values[(u64) cell[i + AHEAD + k < n ? i + AHEAD + k : n - 1] * (hs / 2) + me];
        #pragma unroll
        for (unsigned k = 0; k < AHEAD; ++k) {
            if (i + k >= n) break;
            lo = __fmaf_rn(weight[i + k], from_bf16(now[k] & 0xffffu), lo);
            hi = __fmaf_rn(weight[i + k], from_bf16(now[k] >> 16), hi);
        }
        #pragma unroll
        for (unsigned k = 0; k < AHEAD; ++k) now[k] = next[k];
    }
    float *to = out + ((u64) t * heads + h) * hs + 2 * me;
    to[0] = lo;
    to[1] = hi;
}

#define VALUES 256u

// As look_dots for 16 heads of 256 values, for calls of many words: a thread takes one cell for all
// heads, so that a key is read once a word. Cell s of heads 4g .. 4g + 3 is probs[(4t + g) * top_k + s].
extern "C" __global__ void look_dots_all(const float *q, const uint4 *keys, const unsigned *selected, const unsigned *count, float4 *probs,
                                         unsigned tokens, unsigned top_k, unsigned span, float scale) {
    __shared__ float4 query[VALUES][4];
    const unsigned cuts = (span + BLOCK - 1) / BLOCK, t = blockIdx.x / cuts, first = blockIdx.x % cuts * BLOCK, me = threadIdx.x;
    if (t >= tokens || blockDim.x != BLOCK || first >= count[t]) return;
    const float *qt = q + (u64) t * 16 * VALUES;
    #pragma unroll
    for (unsigned i = me; i < 4 * VALUES; i += BLOCK) {
        const float *row = qt + i % 4 * 4 * VALUES + i / 4;
        query[i / 4][i % 4] = make_float4(row[0], row[VALUES], row[2 * VALUES], row[3 * VALUES]);
    }
    __syncthreads();
    const unsigned s = first + me;
    if (s >= count[t]) return;
    const uint4 *key = keys + (u64) selected[(u64) t * top_k + s] * (VALUES / 8);
    float4 acc[4];
    #pragma unroll
    for (unsigned g = 0; g < 4; ++g) acc[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll 1
    for (unsigned j = 0; j < VALUES / 16; ++j) {
        const uint4 k[2] = {key[2 * j], key[2 * j + 1]};
        #pragma unroll
        for (unsigned a = 0; a < 16; ++a) {
            const unsigned w = (&k[a / 8].x)[a / 2 % 4];
            const float v = __uint_as_float(a % 2 ? w & 0xffff0000u : w << 16);
            #pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                const float4 x = query[16 * j + a][g];
                acc[g].x = __fmaf_rn(x.x, v, acc[g].x);
                acc[g].y = __fmaf_rn(x.y, v, acc[g].y);
                acc[g].z = __fmaf_rn(x.z, v, acc[g].z);
                acc[g].w = __fmaf_rn(x.w, v, acc[g].w);
            }
        }
    }
    #pragma unroll
    for (unsigned g = 0; g < 4; ++g)
        probs[(u64) (4 * t + g) * top_k + s] = make_float4(acc[g].x * scale, acc[g].y * scale, acc[g].z * scale, acc[g].w * scale);
}

static __device__ __forceinline__ float4 over_block4(float4 v, float4 *part, bool most) {
    part[threadIdx.x] = v;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) {
            const float4 a = part[threadIdx.x], b = part[threadIdx.x + half];
            part[threadIdx.x] = most ? make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w))
                                     : make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
        __syncthreads();
    }
    v = part[0];
    __syncthreads();
    return v;
}

#define SOON 16u

// As look_blend, after look_dots_all: one block for each token and four heads, so that a value row
// is read four times a word. Every head's sum still takes the cells in their order.
extern "C" __global__ void look_blend_four(const unsigned *values, const unsigned *selected, const unsigned *count, const float4 *probs, float *out,
                                           unsigned tokens, unsigned top_k) {
    __shared__ float4 part[BLOCK], weight[HELD];
    const unsigned t = blockIdx.x / 4, me = threadIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned n = count[t];
    const unsigned *sel = selected + (u64) t * top_k;
    const float4 *p = probs + (u64) blockIdx.x * top_k;
    float4 most = make_float4(-3.0e38f, -3.0e38f, -3.0e38f, -3.0e38f);
    for (unsigned i = me; i < n; i += BLOCK) {
        const float4 v = p[i];
        weight[i] = v;
        most = make_float4(fmaxf(most.x, v.x), fmaxf(most.y, v.y), fmaxf(most.z, v.z), fmaxf(most.w, v.w));
    }
    most = over_block4(most, part, true);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (unsigned i = me; i < n; i += BLOCK) {
        const float4 v = weight[i], e = make_float4(expf(v.x - most.x), expf(v.y - most.y), expf(v.z - most.z), expf(v.w - most.w));
        weight[i] = e;
        sum = make_float4(sum.x + e.x, sum.y + e.y, sum.z + e.z, sum.w + e.w);
    }
    sum = over_block4(sum, part, false);
    const float4 inv = make_float4(1.0f / sum.x, 1.0f / sum.y, 1.0f / sum.z, 1.0f / sum.w);
    for (unsigned i = me; i < n; i += BLOCK) {
        const float4 v = weight[i];
        weight[i] = make_float4(v.x * inv.x, v.y * inv.y, v.z * inv.z, v.w * inv.w);
    }
    __syncthreads();
    float4 lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f), hi = lo;
    unsigned now[SOON], next[SOON];
    #pragma unroll
    for (unsigned k = 0; k < SOON; ++k) now[k] = values[(u64) sel[k < n ? k : n - 1] * (VALUES / 2) + me];
    #pragma unroll 1
    for (unsigned i = 0; i < n; i += SOON) {
        #pragma unroll
        for (unsigned k = 0; k < SOON; ++k) next[k] = values[(u64) sel[i + SOON + k < n ? i + SOON + k : n - 1] * (VALUES / 2) + me];
        #pragma unroll
        for (unsigned k = 0; k < SOON; ++k) {
            if (i + k >= n) break;
            const float4 w = weight[i + k];
            const float a = from_bf16(now[k] & 0xffffu), b = from_bf16(now[k] >> 16);
            lo = make_float4(__fmaf_rn(w.x, a, lo.x), __fmaf_rn(w.y, a, lo.y), __fmaf_rn(w.z, a, lo.z), __fmaf_rn(w.w, a, lo.w));
            hi = make_float4(__fmaf_rn(w.x, b, hi.x), __fmaf_rn(w.y, b, hi.y), __fmaf_rn(w.z, b, hi.z), __fmaf_rn(w.w, b, hi.w));
        }
        #pragma unroll
        for (unsigned k = 0; k < SOON; ++k) now[k] = next[k];
    }
    float *to = out + (u64) (4 * blockIdx.x) * VALUES + 2 * me;
    to[0] = lo.x;
    to[1] = hi.x;
    to[VALUES] = lo.y;
    to[VALUES + 1] = hi.y;
    to[2 * VALUES] = lo.z;
    to[2 * VALUES + 1] = hi.z;
    to[3 * VALUES] = lo.w;
    to[3 * VALUES + 1] = hi.w;
}
