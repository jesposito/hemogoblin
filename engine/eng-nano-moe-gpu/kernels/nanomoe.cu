// Nano's latent mixture-of-experts feed-forward in five launches. Every buffer holds one token
// after another. The session launches blocks of 128 threads. The expert banks are a pool of
// slots: `slots[g]` is where chosen expert g lives. The host fills every slot a launch reads;
// MISS marks one it has not, and such an expert is skipped.
// Refresh the embedded PTX with `make ptx`.

#include "weight.cuh"
#include "iq_units.cuh"

#define BLOCK 128u
#define MISS 0xffffffffu

static __device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

// max(16 * tanh(x / 16), 0) squared.
static __device__ __forceinline__ float act(float v) {
    const float c = fmaxf(16.0f * tanhf(v / 16.0f), 0.0f);
    return c * c;
}

// One matrix row times x, in every thread. The row is cut into `split` (1 or 4) equal pieces,
// one a warp; the caller picks 4 only when a piece is a whole number of stored blocks.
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

// Rows r0.. of one bank times x, for the formats in iq_units.cuh, k a multiple of 256. A
// thread owns one 32-value unit of x, reads it once and walks eight rows with it; each row's
// partial sums are then added in column order. So x is read once a thread, not once a weight.
// x is on a 16-byte boundary and read four floats a load.
template<class D>
static __device__ __forceinline__ void cols(const Byte *bank, const float *x, float *y, U k, U rows, U r0, U act_on, float *part) {
    const U units = k / 32, per = BLOCK / units;
    const U u = threadIdx.x % units, j = threadIdx.x / units;
    if (j < per) {
        float xr[32];
        const float4 *x4 = reinterpret_cast<const float4 *>(x + 32 * u);
        #pragma unroll
        for (U m = 0; m < 8; ++m) { const float4 f = x4[m]; xr[4 * m] = f.x; xr[4 * m + 1] = f.y; xr[4 * m + 2] = f.z; xr[4 * m + 3] = f.w; }
        for (U i = 0; i < 8; ++i) {
            const U lr = j + i * per;
            if (r0 + lr >= rows) break;
            const U at = (r0 + lr) * k + 32 * u;
            float v[32];
            D::decode32(bank + (unsigned long long) D::bytes * (at / 256), (at / 32) % 8, v);
            float acc = 0.0f;
            #pragma unroll
            for (U m = 0; m < 32; ++m) acc = __fmaf_rn(v[m], xr[m], acc);
            part[lr * units + u] = acc;
        }
    }
    __syncthreads();
    const U lr = threadIdx.x;
    if (lr >= per * 8 || r0 + lr >= rows) return;
    float acc = 0.0f;
    for (U c = 0; c < units; ++c) acc += part[lr * units + c];
    y[r0 + lr] = act_on ? act(acc) : acc;
}

// y[g][row] = bank slots[g] row . x[g / fan], through act() when `act_on`. A block takes
// (128 / (k / 32)) * 8 rows of one route; k is 256 to 4096. A missing route is left alone.
extern "C" __global__ void nmoe_cols(const void *w, const float *x, const unsigned *slots, float *y, unsigned k, unsigned rows, unsigned routes,
                                     unsigned fan, unsigned kind, unsigned long long stride, unsigned act_on) {
    __shared__ float part[1024];
    if (blockDim.x != BLOCK) return;
    const U size = (BLOCK / (k / 32)) * 8, nb = (rows + size - 1) / size;
    const U g = blockIdx.x / nb;
    if (g >= routes || slots[g] == MISS) return;
    const Byte *bank = static_cast<const Byte *>(w) + slots[g] * stride;
    const float *xg = x + (unsigned long long) (g / fan) * k;
    float *yg = y + (unsigned long long) g * rows;
    const U r0 = (blockIdx.x % nb) * size;
    if (kind == 16) cols<Iq2xxs>(bank, xg, yg, k, rows, r0, act_on, part);
    else if (kind == 17) cols<Iq2xs>(bank, xg, yg, k, rows, r0, act_on, part);
    else if (kind == 18) cols<Iq3xxs>(bank, xg, yg, k, rows, r0, act_on, part);
    else if (kind == 21) cols<Iq3s>(bank, xg, yg, k, rows, r0, act_on, part);
    else cols<Iq2s>(bank, xg, yg, k, rows, r0, act_on, part);
}

// First launch: one block for each router row, latent row and shared hidden unit of each token.
// probs = sigmoid(router . x_sc), z = latent_down . x_sc, shared = act(shared_up . x_sh).
extern "C" __global__ void nmoe_first(const void *router, const void *ldown, const void *sup, const float *x_sc, const float *x_sh,
                                      float *probs, float *z, float *shared, unsigned d, unsigned experts, unsigned latent, unsigned sff,
                                      unsigned tokens, unsigned split, unsigned router_kind, unsigned ldown_kind, unsigned sup_kind) {
    __shared__ float part[4];
    const unsigned rows = experts + latent + sff;
    const unsigned t = blockIdx.x / rows;
    const unsigned r = blockIdx.x % rows;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *xt = x_sc + (unsigned long long) t * d;
    if (r < experts) {
        const float v = row_dot(router, r * d, xt, d, router_kind, split, part);
        if (threadIdx.x == 0) probs[(unsigned long long) t * experts + r] = sigmoid(v);
    } else if (r < experts + latent) {
        const unsigned l = r - experts;
        const float v = row_dot(ldown, l * d, xt, d, ldown_kind, split, part);
        if (threadIdx.x == 0) z[(unsigned long long) t * latent + l] = v;
    } else {
        const unsigned h = r - experts - latent;
        const float v = row_dot(sup, h * d, x_sh + (unsigned long long) t * d, d, sup_kind, split, part);
        if (threadIdx.x == 0) shared[(unsigned long long) t * sff + h] = act(v);
    }
}

// Second launch: one block a token. ids = the `k` experts with the largest probs + bias, largest
// first, the lower id of equals; weights = their probs * scale / sum. Scores stay in registers and
// the largest left is taken `k` times, as in q4moe_gpu's moe_pick. At most 1,024 scores, 128 choices.
#define HELD 8u
extern "C" __global__ void nmoe_pick(const float *probs, const float *bias, unsigned *ids, float *weights, unsigned n, unsigned k,
                                     unsigned tokens, float scale) {
    __shared__ float best[4];
    __shared__ unsigned from[4];
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x, me = threadIdx.x, warp = me / 32;
    if (t >= tokens || blockDim.x != BLOCK || n > HELD * BLOCK || k > BLOCK || k > n) return;
    const float *p = probs + (unsigned long long) t * n;
    float v[HELD];
    #pragma unroll
    for (unsigned j = 0; j < HELD; ++j) {
        const unsigned i = j * BLOCK + me;
        v[j] = i < n ? p[i] + bias[i] : -INFINITY;
    }
    unsigned mine = 0;
    for (unsigned r = 0; r < k; ++r) {
        float high = v[0];
        unsigned id = me;
        #pragma unroll
        for (unsigned j = 1; j < HELD; ++j) if (v[j] > high) { high = v[j]; id = j * BLOCK + me; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, high, o, 32);
            const unsigned at = __shfl_xor_sync(0xffffffffu, id, o, 32);
            if (other > high || (other == high && at < id)) { high = other; id = at; }
        }
        __syncthreads();
        if (me % 32 == 0) { best[warp] = high; from[warp] = id; }
        __syncthreads();
        high = best[0];
        id = from[0];
        #pragma unroll
        for (unsigned q = 1; q < 4; ++q) if (best[q] > high || (best[q] == high && from[q] < id)) { high = best[q]; id = from[q]; }
        // A biased score may be negative, so a taken one becomes -infinity.
        if (id % BLOCK == me) v[id / BLOCK] = -INFINITY;
        if (me == r) mine = id;
    }
    if (me < k) { ids[(unsigned long long) t * k + me] = mine; part[me] = p[mine]; }
    __syncthreads();
    if (me == 0) {
        float sum = 0.0f;
        for (unsigned i = 0; i < k; ++i) sum += part[i];
        best[0] = scale / (sum + 1.0e-20f);
    }
    __syncthreads();
    if (me < k) weights[(unsigned long long) t * k + me] = part[me] * best[0];
}

// Third launch: one block for each hidden unit of each chosen expert.
// hidden[t][e][r] = act(up row r of the expert's slot . z[t]). A missing expert is left alone.
extern "C" __global__ void nmoe_hidden(const void *up, const float *z, const unsigned *slots, float *hidden, unsigned latent, unsigned ff,
                                       unsigned used, unsigned tokens, unsigned split, unsigned kind, unsigned long long stride) {
    __shared__ float part[4];
    if (blockDim.x != BLOCK) return;
    const unsigned g = blockIdx.x / ff;
    const unsigned r = blockIdx.x % ff;
    if (g >= tokens * used || blockDim.x != BLOCK) return;
    const unsigned slot = slots[g];
    if (slot == MISS) return;
    const void *bank = (const unsigned char *) up + slot * stride;
    const float v = row_dot(bank, r * latent, z + (unsigned long long) (g / used) * latent, latent, kind, split, part);
    if (threadIdx.x == 0) hidden[blockIdx.x] = act(v);
}

// Fourth launch: one block for each latent channel of each token. Warp q takes the chosen
// experts q, q + 4, ... sum[t][l] = sum of weights * (down row l . hidden).
extern "C" __global__ void nmoe_latent(const void *down, const float *hidden, const unsigned *slots, const float *weights, float *sum,
                                       unsigned latent, unsigned ff, unsigned used, unsigned tokens, unsigned kind, unsigned long long stride) {
    __shared__ float part[4];
    const unsigned t = blockIdx.x / latent;
    const unsigned l = blockIdx.x % latent;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const unsigned q = threadIdx.x / 32;
    float acc = 0.0f;
    for (unsigned e = q; e < used; e += 4) {
        const unsigned g = t * used + e;
        if (slots[g] == MISS) continue;
        const void *bank = (const unsigned char *) down + slots[g] * stride;
        const float *h = hidden + (unsigned long long) g * ff;
        acc += weights[g] * dot(bank, l * ff, h, ff, kind);
    }
    if (threadIdx.x % 32 == 0) part[q] = acc;
    __syncthreads();
    if (threadIdx.x == 0) sum[blockIdx.x] = part[0] + part[1] + part[2] + part[3];
}

// Last launch: one block for each output channel of each token.
// out[t][j] = latent_up row j . (sum[t] / sqrt(mean(sum[t]^2) + eps) * norm) + shared_down row j . shared[t].
// ponytail: one weight at a time, so a packed row is decoded per value; give the normed latent
// its own launch and use dot() if this shows up in a profile.
extern "C" __global__ void nmoe_out(const void *lup, const void *sdown, const float *sum, const float *norm, const float *shared, float *out,
                                    unsigned d, unsigned latent, unsigned sff, unsigned tokens, float eps, unsigned lup_kind, unsigned sdown_kind) {
    __shared__ double part[BLOCK];
    const unsigned t = blockIdx.x / d;
    const unsigned j = blockIdx.x % d;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *st = sum + (unsigned long long) t * latent;
    const float *ht = shared + (unsigned long long) t * sff;
    double sq = 0.0;
    for (unsigned i = threadIdx.x; i < latent; i += BLOCK) sq += (double) (st[i] * st[i]);
    part[threadIdx.x] = sq;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    const float scale = 1.0f / sqrtf((float) (part[0] / (double) latent) + eps);
    __syncthreads();
    float acc = 0.0f;
    for (unsigned i = threadIdx.x; i < latent; i += BLOCK) acc = __fmaf_rn(weight(lup, j * latent + i, lup_kind), st[i] * scale * norm[i], acc);
    for (unsigned i = threadIdx.x; i < sff; i += BLOCK) acc = __fmaf_rn(weight(sdown, j * sff + i, sdown_kind), ht[i], acc);
    part[threadIdx.x] = (double) acc;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = (float) part[0];
}

// With `units`, the norm has its own launch, one block a token, in place:
// sum[t] = sum[t] / sqrt(mean(sum[t]^2) + eps) * norm.
extern "C" __global__ void nmoe_norm(float *sum, const float *norm, unsigned latent, unsigned tokens, float eps) {
    __shared__ double part[BLOCK];
    const unsigned t = blockIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    float *st = sum + (unsigned long long) t * latent;
    double sq = 0.0;
    for (unsigned i = threadIdx.x; i < latent; i += BLOCK) sq += (double) (st[i] * st[i]);
    part[threadIdx.x] = sq;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    const float scale = 1.0f / sqrtf((float) (part[0] / (double) latent) + eps);
    for (unsigned i = threadIdx.x; i < latent; i += BLOCK) st[i] = st[i] * scale * norm[i];
}

// And the last launch, one block for each output channel of each token, is two row products:
// out[t][j] = latent_up row j . normed[t] + shared_down row j . shared[t].
extern "C" __global__ void nmoe_rows(const void *lup, const void *sdown, const float *normed, const float *shared, float *out, unsigned d,
                                     unsigned latent, unsigned sff, unsigned tokens, unsigned lup_kind, unsigned sdown_kind, unsigned lup_split,
                                     unsigned sdown_split) {
    __shared__ float part[4];
    const unsigned t = blockIdx.x / d;
    const unsigned j = blockIdx.x % d;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float a = row_dot(lup, j * latent, normed + (unsigned long long) t * latent, latent, lup_kind, lup_split, part);
    const float b = row_dot(sdown, j * sff, shared + (unsigned long long) t * sff, sff, sdown_kind, sdown_split, part);
    if (threadIdx.x == 0) out[blockIdx.x] = a + b;
}

// For products done outside this file: hidden = act(hidden), a thread a value.
extern "C" __global__ void nmoe_act(float *hidden, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) hidden[i] = act(hidden[i]);
}

// x = sigmoid(x), a thread a value.
extern "C" __global__ void nmoe_sigmoid(float *x, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = sigmoid(x[i]);
}

// out = a + b, a thread a value.
extern "C" __global__ void nmoe_add(const float *a, const float *b, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// And sum[t][l] = sum over a token's chosen experts of weights * parts[expert][l], added in
// expert order, a missing expert left out. A thread a latent channel.
extern "C" __global__ void nmoe_mix(const float *parts, const float *weights, float *sum, unsigned latent, unsigned used, unsigned tokens,
                                    const unsigned *slots) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = i / latent, l = i % latent;
    if (t >= tokens) return;
    float acc = 0.0f;
    for (unsigned e = 0; e < used; ++e) if (slots[t * used + e] != MISS) acc += weights[t * used + e] * parts[(unsigned long long) (t * used + e) * latent + l];
    sum[i] = acc;
}
