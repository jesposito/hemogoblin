// Nano's stream rules. A token's residual is three streams of `d` floats, one token after
// another. Refresh the embedded PTX with `make ptx`.

#define BLOCK 128u

// A branch's input for one token a block: mixed = a0 * s0 + a1 * s1 + a2 * s2 over the three
// streams, then out = mixed * w / sqrt(mean(mixed^2) + eps).
extern "C" __global__ void read_norm(const float *x, float *mixed, float *out, const float *w, float a0, float a1, float a2,
                                     unsigned d, unsigned tokens, float eps) {
    __shared__ float part[BLOCK];
    if (blockIdx.x >= tokens || blockDim.x != BLOCK) return;
    const float *s = x + (unsigned long long) blockIdx.x * 3 * d;
    float *m = mixed + (unsigned long long) blockIdx.x * d;
    float *to = out + (unsigned long long) blockIdx.x * d;
    float sq = 0.0f;
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) {
        const float v = a0 * s[j] + a1 * s[d + j] + a2 * s[2 * d + j];
        m[j] = v;
        sq += v * v;
    }
    part[threadIdx.x] = sq;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(part[0] / (float) d + eps);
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
