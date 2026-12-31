// Qwen4Exp loop transforms between passes. Buffers hold one token after another, each token
// `streams` rows of `d` floats. One 128-thread block a row. Refresh with `make ptx`.

#define BLOCK 128u

// sqrt(mean(x^2) + eps) of one row, in every thread. `part` is shared, BLOCK floats.
static __device__ __forceinline__ float rms(const float *x, unsigned d, float eps, float *part) {
    float sq = 0.0f;
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) sq += x[j] * x[j];
    part[threadIdx.x] = sq;
    __syncthreads();
    for (unsigned half = BLOCK / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) part[threadIdx.x] += part[threadIdx.x + half];
        __syncthreads();
    }
    const float r = sqrtf(part[0] / (float) d + eps);
    __syncthreads();
    return r;
}

extern "C" __global__ void copy(const float *from, float *to, unsigned long long n) {
    const unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[i] = from[i];
}

// out = w * x / rms(x), row by row. Token t's rows go to rows t * stride + shift onward of
// `out`, so two calls can lay two residuals side by side.
extern "C" __global__ void loop_norm(const float *x, const float *w, float *out, unsigned d, unsigned streams, unsigned tokens,
                                     unsigned stride, unsigned shift, float eps) {
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x / streams;
    const unsigned s = blockIdx.x % streams;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *xr = x + (unsigned long long) blockIdx.x * d;
    float *o = out + ((unsigned long long) t * stride + shift + s) * d;
    const float r = rms(xr, d, eps, part);
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) o[j] = w[s * d + j] * xr[j] / r;
}

// The residual an extra pass starts from: x = a + gs * (like - a) + gm * delta, with `like`
// (token t's first `streams` rows of `cat`) and `delta` each rescaled to the rms of the anchor a.
extern "C" __global__ void loop_enter(const float *anchor, const float *cat, const float *delta, const float *gs, const float *gm, float *x,
                                      unsigned d, unsigned streams, unsigned tokens, float eps) {
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x / streams;
    const unsigned s = blockIdx.x % streams;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *a = anchor + (unsigned long long) blockIdx.x * d;
    const float *like = cat + ((unsigned long long) t * 2 * streams + s) * d;
    const float *dl = delta + (unsigned long long) blockIdx.x * d;
    float *o = x + (unsigned long long) blockIdx.x * d;
    const float ra = rms(a, d, eps, part);
    const float kl = ra / rms(like, d, eps, part);
    const float kd = ra / rms(dl, d, eps, part);
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) o[j] = a[j] + gs[s * d + j] * (like[j] * kl - a[j]) + gm[s * d + j] * (dl[j] * kd);
}

// Steers x in place: x = opd * x + gamma * push, with push rescaled to the rms of x.
extern "C" __global__ void loop_steer(const float *push, const float *opd, const float *gamma, float *x, unsigned d, unsigned streams,
                                      unsigned tokens, float eps) {
    __shared__ float part[BLOCK];
    const unsigned s = blockIdx.x % streams;
    if (blockIdx.x / streams >= tokens || blockDim.x != BLOCK) return;
    const float *p = push + (unsigned long long) blockIdx.x * d;
    float *o = x + (unsigned long long) blockIdx.x * d;
    const float k = rms(o, d, eps, part) / rms(p, d, eps, part);
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) o[j] = opd[s * d + j] * o[j] + gamma[s * d + j] * (p[j] * k);
}

// The draft block's projection input, one block a token and stream: row t * streams + s of
// `pair` is the token's normed embedding, then stream s of its hidden row normed over all
// `streams` together.
extern "C" __global__ void draft_pair(const float *emb, const float *hidden, const float *enorm, const float *hnorm, float *pair,
                                      unsigned d, unsigned streams, unsigned tokens, float eps) {
    __shared__ float part[BLOCK];
    const unsigned t = blockIdx.x / streams;
    const unsigned s = blockIdx.x % streams;
    if (t >= tokens || blockDim.x != BLOCK) return;
    const float *e = emb + (unsigned long long) t * d;
    const float *h = hidden + (unsigned long long) t * streams * d;
    float *o = pair + (unsigned long long) blockIdx.x * 2 * d;
    const float er = rms(e, d, eps, part);
    const float hr = rms(h, streams * d, eps, part);
    for (unsigned j = threadIdx.x; j < d; j += BLOCK) {
        o[j] = enorm[j] * e[j] / er;
        o[d + j] = hnorm[s * d + j] * h[s * d + j] / hr;
    }
}
