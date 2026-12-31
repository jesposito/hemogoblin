// Qwen4Exp hyper-connection mixer and mixture-of-experts steps that are not matrix products.
// Every buffer holds one token after another. The session launches blocks of 128 threads.
// Refresh the embedded PTX with `make ptx`.

#include "weight.cuh"

#define BLOCK 128u

// Rows of a few experts out of a bank whose expert dimension is folded into its rows, one warp
// a row: y[g][r] = row (ids[g] * rows + r) of w . x[g / fan]. `fan` groups share one input, so
// it is the experts per token for gate and up and 1 for down. Unchosen experts are never read.
extern "C" __global__ void moe_gather(const void *w, const float *x, float *y, const unsigned *ids, unsigned groups, unsigned rows, unsigned k, unsigned fan, unsigned kind) {
    const unsigned long long i = ((unsigned long long) blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= (unsigned long long) groups * rows) return;
    const unsigned g = (unsigned) (i / rows);
    const unsigned r = (unsigned) (i % rows);
    const float s = dot(w, (ids[g] * rows + r) * k, x + (unsigned long long) (g / fan) * k, k, kind);
    if (threadIdx.x % 32 == 0) y[i] = s;
}

static __device__ __forceinline__ unsigned long long thread() {
    return (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
}

static __device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

// u = x / sqrt(mean(x^2) + eps) * w for each `d`-wide row; one block a row. Row r uses weight
// row r % streams, so `w` is one token's norm.
extern "C" __global__ void hc_norm(const float *x, const float *w, float *u, unsigned d, unsigned streams, unsigned rows, float eps) {
    __shared__ double part[BLOCK];
    const unsigned row = blockIdx.x;
    if (row >= rows || blockDim.x != BLOCK) return;
    const float *xr = x + (unsigned long long) row * d;
    const float *wr = w + (unsigned long long) (row % streams) * d;
    float *ur = u + (unsigned long long) row * d;
    double sum = 0.0;
    for (unsigned i = threadIdx.x; i < d; i += BLOCK) sum += (double) (xr[i] * xr[i]);
    part[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    const float scale = 1.0f / sqrtf((float) (part[0] / (double) d) + eps);
    for (unsigned i = threadIdx.x; i < d; i += BLOCK) ur[i] = xr[i] * scale * wr[i];
}

// Splits each token's `rank + extra` projection: low = SiLU(lo * share) for the first `rank`,
// logits = lo * share for the rest (`extra` is 0 for a head mixer).
extern "C" __global__ void hc_low(const float *lo, float *low, float *logits, unsigned rank, unsigned extra, unsigned tokens, float share) {
    const unsigned long long i = thread();
    const unsigned stride = rank + extra;
    if (i >= (unsigned long long) tokens * stride) return;
    const unsigned long long t = i / stride;
    const unsigned at = (unsigned) (i % stride);
    const float v = lo[i] * share;
    if (at < rank) low[t * rank + at] = v / (1.0f + expf(-v));
    else logits[t * extra + (at - rank)] = v;
}

// out[t][j] = share * sum over streams of u * sigmoid(gate), streams added in order.
extern "C" __global__ void hc_mean(const float *u, const float *gate, float *out, unsigned d, unsigned streams, unsigned tokens, float share) {
    const unsigned long long i = thread();
    if (i >= (unsigned long long) tokens * d) return;
    const unsigned long long t = i / d;
    const unsigned j = (unsigned) (i % d);
    const unsigned long long base = t * streams * d + j;
    float sum = 0.0f;
    for (unsigned k = 0; k < streams; ++k) sum += u[base + (unsigned long long) k * d] * sigmoid(gate[base + (unsigned long long) k * d]);
    out[i] = sum * share;
}

// x[t][k][j] += 2 * sigmoid(logits[t][k]) * branch[t][j].
extern "C" __global__ void hc_inject(float *x, const float *branch, const float *logits, unsigned d, unsigned streams, unsigned tokens) {
    const unsigned long long i = thread();
    const unsigned long long wide = (unsigned long long) streams * d;
    if (i >= tokens * wide) return;
    const unsigned long long t = i / wide;
    const unsigned at = (unsigned) (i % wide);
    x[i] += branch[t * d + at % d] * (2.0f * sigmoid(logits[t * streams + at / d]));
}

// One thread a token: softmax of its `n` router logits in place, then the `k` likeliest experts,
// likeliest first and ties to the lower id, with their shares of the chosen probability.
extern "C" __global__ void moe_route(float *probs, unsigned *ids, float *weights, unsigned n, unsigned k, unsigned tokens, float floor) {
    const unsigned long long t = thread();
    if (t >= tokens) return;
    float *p = probs + t * n;
    unsigned *order = ids + t * k;
    float *w = weights + t * k;
    float most = p[0];
    for (unsigned i = 1; i < n; ++i) most = fmaxf(most, p[i]);
    double sum = 0.0;
    for (unsigned i = 0; i < n; ++i) {
        p[i] = expf(p[i] - most);
        sum += (double) p[i];
    }
    const float inv = (float) (1.0 / sum);
    unsigned have = 0;
    for (unsigned i = 0; i < n; ++i) {
        p[i] *= inv;
        unsigned at = have;
        while (at > 0 && p[i] > p[order[at - 1]]) --at;
        if (at == k) continue;
        if (have < k) ++have;
        for (unsigned j = have - 1; j > at; --j) order[j] = order[j - 1];
        order[at] = i;
    }
    double chosen = 0.0;
    for (unsigned i = 0; i < k; ++i) chosen += (double) p[order[i]];
    const float total = fmaxf((float) chosen, floor);
    for (unsigned i = 0; i < k; ++i) w[i] = p[order[i]] / total;
}

// a = SiLU(a) * b.
extern "C" __global__ void moe_swiglu(float *a, const float *b, unsigned long long n) {
    const unsigned long long i = thread();
    if (i < n) a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
}

// out[t][j] = sum over the `k` chosen experts of y[t][i][j] * weights[t][i], in order, plus
// shared[t][j] * sigmoid(gate[t]).
extern "C" __global__ void moe_sum(const float *y, const float *weights, const float *shared, const float *gate, float *out, unsigned d, unsigned k, unsigned tokens) {
    const unsigned long long i = thread();
    if (i >= (unsigned long long) tokens * d) return;
    const unsigned long long t = i / d;
    const unsigned j = (unsigned) (i % d);
    float sum = 0.0f;
    for (unsigned e = 0; e < k; ++e) sum += y[(t * k + e) * d + j] * weights[t * k + e];
    out[i] = sum + shared[i] * sigmoid(gate[t]);
}

// ---- Fused forms: few launches, one 128-thread block (four warps) a row. ----

static __device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The sum of `v` over the whole block, in every thread. `part` is four shared floats.
static __device__ __forceinline__ float block_sum(float v, float *part) {
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    v = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return v;
}

// One matrix row times x, in every thread. The row is cut into `split` (1 or 4) equal pieces,
// one a warp; the caller picks 4 only when a piece is a whole number of 256-value blocks.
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

// Mixer read side, first launch: one block for each row of `down` and token. Normalises the
// residual on the fly, then low = SiLU(row . u * share) for the first `rank` rows and
// logits = row . u * share for the rest. Row 0 also leaves each stream's norm scale in `scales`.
extern "C" __global__ void hc_down(const float *x, const float *nw, const void *down, float *low, float *logits, float *scales,
                                   unsigned d, unsigned streams, unsigned rank, unsigned extra, unsigned tokens, float eps, float share, unsigned kind) {
    __shared__ float part[4];
    __shared__ float scale[8];
    const unsigned rows = rank + extra;
    const unsigned t = blockIdx.x / rows;
    const unsigned r = blockIdx.x % rows;
    if (t >= tokens || blockDim.x != BLOCK || streams > 8) return;
    const unsigned wide = streams * d;
    const float *xt = x + (unsigned long long) t * wide;
    for (unsigned s = 0; s < streams; ++s) {
        float sq = 0.0f;
        for (unsigned j = threadIdx.x; j < d; j += BLOCK) sq += xt[s * d + j] * xt[s * d + j];
        sq = block_sum(sq, part);
        if (threadIdx.x == 0) scale[s] = 1.0f / sqrtf(sq / (float) d + eps);
    }
    __syncthreads();
    float acc = 0.0f;
    for (unsigned e = threadIdx.x; e < wide; e += BLOCK) acc = __fmaf_rn(weight(down, r * wide + e, kind), xt[e] * scale[e / d] * nw[e], acc);
    const float v = block_sum(acc, part) * share;
    if (threadIdx.x != 0) return;
    if (r < rank) low[(unsigned long long) t * rank + r] = v / (1.0f + expf(-v));
    else logits[(unsigned long long) t * extra + (r - rank)] = v;
    if (r == 0) for (unsigned s = 0; s < streams; ++s) scales[(unsigned long long) t * streams + s] = scale[s];
}

// Mixer read side, second launch: one warp for each channel and token.
// out[t][j] = share * sum over streams of u * sigmoid(up row . low).
extern "C" __global__ void hc_up(const float *x, const float *nw, const void *up, const float *low, const float *scales, float *out,
                                 unsigned d, unsigned streams, unsigned rank, unsigned tokens, float share, unsigned kind) {
    const unsigned long long i = thread() / 32;
    if (i >= (unsigned long long) tokens * d) return;
    const unsigned t = (unsigned) (i / d);
    const unsigned j = (unsigned) (i % d);
    const unsigned lane = threadIdx.x % 32;
    const float *lt = low + (unsigned long long) t * rank;
    float total = 0.0f;
    for (unsigned s = 0; s < streams; ++s) {
        float acc = 0.0f;
        for (unsigned c = lane; c < rank; c += 32) acc = __fmaf_rn(weight(up, (s * d + j) * rank + c, kind), lt[c], acc);
        const float g = warp_sum(acc);
        const float u = x[((unsigned long long) t * streams + s) * d + j] * scales[(unsigned long long) t * streams + s] * nw[s * d + j];
        total += u * sigmoid(g);
    }
    if (lane == 0) out[i] = total * share;
}

// Experts, first launch: one block for each router row, shared hidden unit and the shared gate,
// for each token. Leaves router logits in `probs`, SiLU(gate . x) * (up . x) of the shared expert
// in `shared` and shared_router . x in `gate`.
extern "C" __global__ void moe_first(const void *router, const void *sgate, const void *sup, const void *srouter, const float *x,
                                     float *probs, float *shared, float *gate, unsigned d, unsigned experts, unsigned sff, unsigned tokens,
                                     unsigned split, unsigned router_kind, unsigned sgate_kind, unsigned sup_kind, unsigned srouter_kind) {
    __shared__ float part[4];
    const unsigned rows = experts + sff + 1;
    const unsigned t = blockIdx.x / rows;
    const unsigned r = blockIdx.x % rows;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *xt = x + (unsigned long long) t * d;
    if (r < experts) {
        const float v = row_dot(router, r * d, xt, d, router_kind, split, part);
        if (threadIdx.x == 0) probs[(unsigned long long) t * experts + r] = v;
    } else if (r < experts + sff) {
        const unsigned h = r - experts;
        const float a = row_dot(sgate, h * d, xt, d, sgate_kind, split, part);
        const float b = row_dot(sup, h * d, xt, d, sup_kind, split, part);
        if (threadIdx.x == 0) shared[(unsigned long long) t * sff + h] = a / (1.0f + expf(-a)) * b;
    } else {
        const float v = row_dot(srouter, 0, xt, d, srouter_kind, split, part);
        if (threadIdx.x == 0) gate[t] = v;
    }
}

// Experts, third launch (after moe_route): one block for each hidden unit of each chosen expert.
// hidden[t][e][r] = SiLU(gate row . x) * (up row . x), rows of expert ids[t][e] only.
extern "C" __global__ void moe_hidden(const void *gate, const void *up, const float *x, const unsigned *ids, float *hidden,
                                      unsigned d, unsigned ff, unsigned used, unsigned tokens, unsigned split, unsigned gate_kind, unsigned up_kind) {
    __shared__ float part[4];
    const unsigned g = blockIdx.x / ff;
    const unsigned r = blockIdx.x % ff;
    if (g >= tokens * used || blockDim.x != BLOCK) return;
    const float *xt = x + (unsigned long long) (g / used) * d;
    const unsigned at = (ids[g] * ff + r) * d;
    const float a = row_dot(gate, at, xt, d, gate_kind, split, part);
    const float b = row_dot(up, at, xt, d, up_kind, split, part);
    if (threadIdx.x == 0) hidden[blockIdx.x] = a / (1.0f + expf(-a)) * b;
}

// Experts, last launch: one block for each output channel and token. Warp q takes the chosen
// experts q, q + 4, ...; warp 0 also takes the shared expert.
// out[t][j] = sum of weights * (down row . hidden) + sigmoid(gate) * (shared down row . shared).
extern "C" __global__ void moe_out(const void *down, const void *sdown, const float *hidden, const float *shared, const float *gate,
                                   const unsigned *ids, const float *weights, float *out, unsigned d, unsigned ff, unsigned sff, unsigned used,
                                   unsigned tokens, unsigned down_kind, unsigned sdown_kind) {
    __shared__ float part[4];
    const unsigned t = blockIdx.x / d;
    const unsigned j = blockIdx.x % d;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned q = threadIdx.x / 32;
    float acc = 0.0f;
    for (unsigned e = q; e < used; e += 4) {
        const unsigned g = t * used + e;
        acc += weights[g] * dot(down, (ids[g] * d + j) * ff, hidden + (unsigned long long) g * ff, ff, down_kind);
    }
    if (q == 0) acc += sigmoid(gate[t]) * dot(sdown, j * sff, shared + (unsigned long long) t * sff, sff, sdown_kind);
    if (threadIdx.x % 32 == 0) part[q] = acc;
    __syncthreads();
    if (threadIdx.x == 0) out[blockIdx.x] = part[0] + part[1] + part[2] + part[3];
}

// The router's softmax and top `k` for one token a block: softmax of its `n` logits in place,
// then each value's rank (larger first, ties to the lower id) puts the `k` likeliest in `ids`,
// likeliest first, with their shares of the chosen probability in `weights`.
extern "C" __global__ void moe_pick(float *probs, unsigned *ids, float *weights, unsigned n, unsigned k, unsigned tokens, float floor) {
    __shared__ double part[BLOCK];
    const unsigned t = blockIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    float *p = probs + (unsigned long long) t * n;
    double most = -3.0e38;
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) most = fmax(most, (double) p[i]);
    part[threadIdx.x] = most;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] = fmax(part[threadIdx.x], part[threadIdx.x + half]);
        __syncthreads();
    }
    const float top = (float) part[0];
    __syncthreads();
    double sum = 0.0;
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) {
        p[i] = expf(p[i] - top);
        sum += (double) p[i];
    }
    part[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    const float inv = (float) (1.0 / part[0]);
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) p[i] *= inv;
    __syncthreads();
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) {
        const float v = p[i];
        unsigned rank = 0;
        for (unsigned j = 0; j < n; ++j) rank += (p[j] > v || (p[j] == v && j < i)) ? 1u : 0u;
        if (rank < k) ids[(unsigned long long) t * k + rank] = i;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const unsigned *order = ids + (unsigned long long) t * k;
    float *w = weights + (unsigned long long) t * k;
    double chosen = 0.0;
    for (unsigned i = 0; i < k; ++i) chosen += (double) p[order[i]];
    const float total = fmaxf((float) chosen, floor);
    for (unsigned i = 0; i < k; ++i) w[i] = p[order[i]] / total;
}

// Match moe_out's four warp subtotals, with the shared term added to
// subtotal zero. There is no atomic floating point accumulation.
extern "C" __global__ void group_sum(const float *y, const float *sy, const float *weights,
                                    const float *gate, float *out, unsigned d, unsigned used, unsigned n) {
    const unsigned i = index1(), t = i / d, r = i % d;
    if (t >= n) return;
    float part[4] = {};
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned e = j; e < used; e += 4) {
            const unsigned g = t * used + e;
            part[j] += weights[g] * y[g * d + r];
        }
    }
    part[0] += sigmoid(gate[t]) * sy[i];
    out[i] = part[0] + part[1] + part[2] + part[3];
}
