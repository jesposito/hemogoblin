// Nano's stream rules. A token's residual is three streams of `d` floats, one token after
// another. Refresh the embedded PTX with `make ptx`.

#define BLOCK 128u

// The streams' weighted sum at N values of one thread, BLOCK apart, kept in `v` and stored in `m`;
// returns the sum of their squares. Unrolled, so all loads go out before the first is needed.
template<unsigned N>
static __device__ __forceinline__ float read_values(const float *s, float *m, float *v, float a0, float a1, float a2, unsigned d) {
    const unsigned at = threadIdx.x;
    float p[N], q[N], r[N];
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) { p[i] = s[at + i * BLOCK]; q[i] = s[d + at + i * BLOCK]; r[i] = s[2 * d + at + i * BLOCK]; }
    float sq = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        v[i] = a0 * p[i] + a1 * q[i] + a2 * r[i];
        m[at + i * BLOCK] = v[i];
        sq += v[i] * v[i];
    }
    return sq;
}

// 1 / sqrt(mean + eps) from each thread's sum of squares, added in halves: 64 apart, 32, ... 1.
static __device__ __forceinline__ float read_scale(float sq, float *part, unsigned d, float eps) {
    const unsigned at = threadIdx.x;
    part[at] = sq;
    __syncthreads();
    if (at < 32) {
        float sum = (part[at] + part[at + 64]) + (part[at + 32] + part[at + 96]);
        for (int half = 16; half > 0; half >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, half);
        if (at == 0) part[0] = sum;
    }
    __syncthreads();
    return 1.0f / sqrtf(part[0] / (float) d + eps);
}

// A branch's input for one token a block: mixed = a0 * s0 + a1 * s1 + a2 * s2 over the three
// streams, then out = mixed * w / sqrt(mean(mixed^2) + eps).
extern "C" __global__ void read_norm(const float *x, float *mixed, float *out, const float *w, float a0, float a1, float a2,
                                     unsigned d, unsigned tokens, float eps) {
    __shared__ float part[BLOCK];
    if (blockIdx.x >= tokens || blockDim.x != BLOCK) return;
    const float *s = x + (unsigned long long) blockIdx.x * 3 * d;
    float *m = mixed + (unsigned long long) blockIdx.x * d;
    float *to = out + (unsigned long long) blockIdx.x * d;
    if (d == 24 * BLOCK) {
        float v[24], g[24];
        #pragma unroll
        for (unsigned i = 0; i < 24; ++i) g[i] = w[threadIdx.x + i * BLOCK];
        const float inv = read_scale(read_values<24>(s, m, v, a0, a1, a2, d), part, d, eps);
        #pragma unroll
        for (unsigned i = 0; i < 24; ++i) to[threadIdx.x + i * BLOCK] = v[i] * inv * g[i];
        return;
    }
    float sq = 0.0f;
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) {
        const float v = a0 * s[j] + a1 * s[d + j] + a2 * s[2 * d + j];
        m[j] = v;
        sq += v * v;
    }
    const float inv = read_scale(sq, part, d, eps);
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) to[j] = m[j] * inv * w[j];
}

// A branch's output `u` back into the streams, a thread a channel: stream s becomes
// keep_s * stream + write_s * u.
extern "C" __global__ void write_streams(float *x, const float *u, float k0, float k1, float k2, float w0, float w1, float w2,
                                         unsigned d, unsigned tokens) {
    const unsigned long long id = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (unsigned long long) tokens * d) return;
    const unsigned long long t = id / d, i = id % d;
    float *s = x + t * 3 * d;
    const float v = u[id];
    s[i] = k0 * s[i] + w0 * v;
    s[d + i] = k1 * s[d + i] + w1 * v;
    s[2 * d + i] = k2 * s[2 * d + i] + w2 * v;
}

// The dense feed-forward activation in place: max(0, 16 * tanh(x / 16)) squared.
extern "C" __global__ void activate(float *h, unsigned long long n) {
    const unsigned long long id = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const float y = fmaxf(0.0f, 16.0f * tanhf(h[id] / 16.0f));
    h[id] = y * y;
}
