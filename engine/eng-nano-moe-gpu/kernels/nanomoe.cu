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

// One row of an IQ3_XXS (18) or IQ2_S (22) matrix times x, in every lane of a warp. The row
// starts on a 256-weight block and k is a multiple of 256. Each lane takes whole 32-weight
// units, so this adds in another order than dot().
// `probe` is for the timing test only: 2 reads the unit's bytes and skips the decode, 3 decodes
// the row's first block every time so no new weight bytes are read, 4 does nothing, 5 uses 1
// for every input.
template<class D>
static __device__ __forceinline__ float unit_sum(const Byte *p, U at, const float *x, U k, U probe) {
    float acc = 0.0f;
    if (probe == 4) return acc;
    for (U u = threadIdx.x % 32; u < k / 32; u += 32) {
        const U i = at + 32 * u;
        const Byte *item = p + (unsigned long long) D::bytes * ((probe == 3 ? at : i) / 256);
        float v[32];
        if (probe == 2) {
            #pragma unroll
            for (U m = 0; m < 32; ++m) v[m] = float(item[2 + (8 * ((i / 32) % 8) + m) % (D::bytes - 2)]);
        } else {
            D::decode32(item, (i / 32) % 8, v);
        }
        #pragma unroll
        for (U m = 0; m < 32; ++m) acc = __fmaf_rn(v[m], probe == 5 ? 1.0f : x[32 * u + m], acc);
    }
    #pragma unroll
    for (U o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(mask, acc, o);
    return acc;
}

static __device__ __forceinline__ float unit_dot(const void *w, U at, const float *x, U k, U kind, U probe) {
    const Byte *p = static_cast<const Byte *>(w);
    return kind == 18 ? unit_sum<Iq3xxs>(p, at, x, k, probe) : unit_sum<Iq2s>(p, at, x, k, probe);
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

// Second launch: one block a token. Ranks the `n` experts by probability plus bias (larger
// first, ties to the lower id) and keeps the first `k` in `ids`, best first. Each weight is the
// expert's own probability times `scale` over the chosen probabilities' sum.
extern "C" __global__ void nmoe_pick(const float *probs, const float *bias, unsigned *ids, float *weights, unsigned n, unsigned k,
                                     unsigned tokens, float scale) {
    const unsigned t = blockIdx.x;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *p = probs + (unsigned long long) t * n;
    unsigned *order = ids + (unsigned long long) t * k;
    for (unsigned i = threadIdx.x; i < n; i += BLOCK) {
        const float v = p[i] + bias[i];
        unsigned rank = 0;
        for (unsigned j = 0; j < n; ++j) {
            const float o = p[j] + bias[j];
            rank += (o > v || (o == v && j < i)) ? 1u : 0u;
        }
        if (rank < k) order[rank] = i;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float sum = 0.0f;
    for (unsigned i = 0; i < k; ++i) sum += p[order[i]];
    const float gain = scale / (sum + 1.0e-20f);
    for (unsigned i = 0; i < k; ++i) weights[(unsigned long long) t * k + i] = p[order[i]] * gain;
}

// Third launch: one block for each hidden unit of each chosen expert.
// hidden[t][e][r] = act(up row r of the expert's slot . z[t]). A missing expert is left alone.
extern "C" __global__ void nmoe_hidden(const void *up, const float *z, const unsigned *slots, float *hidden, unsigned latent, unsigned ff,
                                       unsigned used, unsigned tokens, unsigned split, unsigned kind, unsigned long long stride, unsigned units) {
    __shared__ float part[4];
    if (blockDim.x != BLOCK) return;
    if (units) {
        // A warp a row, four rows a block.
        const unsigned long long row = (unsigned long long) blockIdx.x * 4 + threadIdx.x / 32;
        const unsigned long long e = row / ff;
        if (e >= (unsigned long long) tokens * used || slots[e] == MISS) return;
        const void *bank = (const unsigned char *) up + slots[e] * stride;
        const float v = unit_dot(bank, (unsigned) (row % ff) * latent, z + (e / used) * latent, latent, kind, units);
        if (threadIdx.x % 32 == 0) hidden[row] = act(v);
        return;
    }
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
                                       unsigned latent, unsigned ff, unsigned used, unsigned tokens, unsigned kind, unsigned long long stride,
                                       unsigned units) {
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
        acc += weights[g] * (units ? unit_dot(bank, l * ff, h, ff, kind, units) : dot(bank, l * ff, h, ff, kind));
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

// out = a + b, a thread a value.
extern "C" __global__ void nmoe_add(const float *a, const float *b, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// And sum[t][l] = sum over a token's chosen experts of weights * parts[expert][l], added in
// expert order. A thread a latent channel.
extern "C" __global__ void nmoe_mix(const float *parts, const float *weights, float *sum, unsigned latent, unsigned used, unsigned tokens) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = i / latent, l = i % latent;
    if (t >= tokens) return;
    float acc = 0.0f;
    for (unsigned e = 0; e < used; ++e) acc += weights[t * used + e] * parts[(unsigned long long) (t * used + e) * latent + l];
    sum[i] = acc;
}
