// One 128-thread block per token and stream. The projections share a
// single value row across streams. Replace the key with the gated value.
static __device__ double sum(double part, double *scratch) {
    const unsigned lane = threadIdx.x;
    scratch[lane] = part;
    __syncthreads();
    for (unsigned step = 64; step; step >>= 1) {
        if (lane < step) scratch[lane] += scratch[lane + step];
        __syncthreads();
    }
    double total = scratch[0];
    __syncthreads();
    return total;
}

extern "C" __global__ void ple_gate(float *key, const float *value, const float *x,
        const float *nk, const float *nq, const float *nc, float *normalized,
        unsigned d, float eps) {
    __shared__ double scratch[128];
    const unsigned base = blockIdx.x * d;
    const unsigned stream = (blockIdx.x % 4) * d;
    const unsigned token = (blockIdx.x / 4) * d;
    double kk = 0, qq = 0;
    for (unsigned i = threadIdx.x; i < d; i += 128) {
        float k = key[base+i], q = x[base+i];
        kk += k * k;
        qq += q * q;
    }
    const float sk = 1.f / sqrtf(float(sum(kk, scratch) / d) + eps);
    const float sq = 1.f / sqrtf(float(sum(qq, scratch) / d) + eps);
    double dot = 0;
    for (unsigned i = threadIdx.x; i < d; i += 128) {
        float k = key[base+i] * sk * nk[stream+i];
        float q = x[base+i] * sq * nq[stream+i];
        dot += k * q;
    }
    const float score = float(sum(dot, scratch)) * (1.f / sqrtf(float(d)));
    const float root = sqrtf(fmaxf(fabsf(score), 1.e-6f));
    const float g = score == 0 ? .5f : 1.f / (1.f + expf(score < 0 ? root : -root));
    double vv = 0;
    for (unsigned i = threadIdx.x; i < d; i += 128) {
        const float v = value[token+i] * g;
        key[base+i] = v;
        vv += v * v;
    }
    const float sv = 1.f / sqrtf(float(sum(vv, scratch) / d) + eps);
    for (unsigned i = threadIdx.x; i < d; i += 128)
        normalized[base+i] = key[base+i] * sv * nc[stream+i];
}

// One writer per channel owns all nine history entries. Read the oldest
// entry before replacing it. A fresh sequence never reads stale history.
extern "C" __global__ void ple_conv(float *x, const float *gated, const float *norm,
        const float *taps, float *history, unsigned width, unsigned count,
        unsigned oldest, unsigned fresh, float *undo, unsigned save) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    if (fresh)
        for (unsigned j = 0; j < 9; ++j) history[j * width + i] = 0;
    for (unsigned t = 0; t < count; ++t) {
        unsigned j = t * width + i;
        float h = taps[4*i] * history[oldest * width + i]
                + taps[4*i+1] * history[(oldest+3) % 9 * width + i]
                + taps[4*i+2] * history[(oldest+6) % 9 * width + i]
                + taps[4*i+3] * norm[j];
        x[j] += gated[j] + h / (1.f + expf(-h));
        if (save) undo[j] = history[oldest * width + i];
        history[oldest * width + i] = norm[j];
        oldest = (oldest+1) % 9;
    }
}

// One writer per channel, in reverse time order to undo ring wraps.
extern "C" __global__ void ple_restore(float *history, const float *undo,
        unsigned width, unsigned count, unsigned kept, unsigned oldest) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    while (count > kept) {
        --count;
        oldest = (oldest+8) % 9;
        history[oldest * width + i] = undo[count * width + i];
    }
}
