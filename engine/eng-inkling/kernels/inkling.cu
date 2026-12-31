// Inkling 2's own steps, exact mode. Products, norms, the weighted value sum and the routed experts
// come from the driver. Launches are rounded up to whole blocks of 128 threads.
typedef unsigned U;
typedef unsigned long long L;
#define BLOCK 128

__device__ __forceinline__ L index1() { return (L) blockIdx.x * blockDim.x + threadIdx.x; }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ double warp_sum(double v) {
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

// The most rows one mix can read, and the most experts a token can use.
#define ROWS 64

// Attention over depth, one block for each query and token. `blocks` holds `m` normed sets of rows,
// `stride` values each, oldest first, and `own` is the normed current one. out[q][t] is query q's mix.
extern "C" __global__ void ink_mix(const float *blocks, const float *own, const float *queries, float *out,
                                   U e, U m, U asked, U n, U stride) {
    __shared__ double part[BLOCK / 32];
    __shared__ float score[ROWS];
    const U q = blockIdx.x / n, t = blockIdx.x % n, me = threadIdx.x;
    if (q >= asked || m >= ROWS || blockDim.x != BLOCK) return;
    const float *query = queries + (L) q * e;
    const float shrink = 1.0f / sqrtf((float) e);
    for (U i = 0; i <= m; ++i) {
        const float *row = (i == m ? own : blocks + (L) i * stride) + (L) t * e;
        double sum = 0;
        for (U j = me; j < e; j += BLOCK) sum += (double) row[j] * query[j];
        sum = warp_sum(sum);
        if (me % 32 == 0) part[me / 32] = sum;
        __syncthreads();
        if (me == 0) score[i] = (float) (part[0] + part[1] + part[2] + part[3]) * shrink;
        __syncthreads();
    }
    if (me == 0) {
        float most = score[0];
        for (U i = 1; i <= m; ++i) most = fmaxf(most, score[i]);
        double sum = 0;
        for (U i = 0; i <= m; ++i) { score[i] = expf(score[i] - most); sum += score[i]; }
        const float inv = (float) (1.0 / sum);
        for (U i = 0; i <= m; ++i) score[i] *= inv;
    }
    __syncthreads();
    float *to = out + ((L) q * n + t) * e;
    for (U j = me; j < e; j += BLOCK) {
        float sum = 0;
        for (U i = 0; i <= m; ++i) sum += score[i] * (i == m ? own : blocks + (L) i * stride)[(L) t * e + j];
        to[j] = sum;
    }
}

// Causal convolution over `past` (taps - 1 rows) followed by `x`, plus the input itself. `extra`,
// if not null, has `taps` more weights a token and head, newest input first.
extern "C" __global__ void ink_convolve(const float *x, const float *w, const float *extra, const float *past, float *out,
                                        U channels, U taps, U heads, U n) {
    const L i = index1();
    if (i >= (L) n * channels) return;
    const U t = i / channels, c = i % channels, kept = taps - 1;
    const float *more = extra ? extra + ((L) t * heads + c / (channels / heads)) * taps : 0;
    float sum = 0;
    for (U j = 0; j < taps; ++j) {
        const U r = t + j;
        const float v = r < kept ? past[(L) r * channels + c] : x[(L) (r - kept) * channels + c];
        sum += v * w[(L) c * taps + j];
        if (more) sum += v * more[kept - j];
    }
    out[i] = (x[i] + sum) * (1.0f / sqrtf((float) ((more ? 2 * taps : taps) + 1)));
}

// Moves `past` on by the call. One thread a channel, oldest row first, so it may work in place.
extern "C" __global__ void ink_keep(const float *x, float *past, U channels, U taps, U n) {
    const L c = index1();
    if (c >= channels) return;
    const U kept = taps - 1;
    for (U r = 0; r < kept; ++r) {
        const U from = r + n;
        past[(L) r * channels + c] = from < kept ? past[(L) from * channels + c] : x[(L) (from - kept) * channels + c];
    }
}

// For each row of `width`: times its head's `gain` (if any), shortened to a length of at most
// `limit`, then grown with the logarithm of the position past `floor` (if not zero). A warp a row.
extern "C" __global__ void ink_clip(float *x, const float *gain, U width, U heads, U n, float limit, U first, U floor, float alpha) {
    const L row = index1() / 32;
    if (row >= (L) n * heads) return;
    x += row * width;
    if (gain) gain += row % heads * width;
    double sum = 0;
    for (U j = threadIdx.x % 32; j < width; j += 32) {
        if (gain) x[j] *= gain[j];
        sum += (double) (x[j] * x[j]);
    }
    const float scale = 1.0f / fmaxf(sqrtf((float) warp_sum(sum)), limit);
    float grow = 1.0f;
    if (floor) grow = fmaf(logf(fmaxf((float) (first + (U) (row / heads) + 1) * (1.0f / (float) floor), 1.0f)), alpha, 1.0f);
    for (U j = threadIdx.x % 32; j < width; j += 32) x[j] = x[j] * scale * limit * grow;
}

// One warp a cell: q . k / sqrt(head) + the bias of the distance - the head's sink. Cells a window
// hides get minus infinity. `window` 0 hides none. The row of token b ends at seen - n + b.
extern "C" __global__ void ink_scores(const float *q, const float *keys, const float *r, const float *bias, const float *sink, float *p,
                                      U heads, U head, U kv_heads, U seen, U n, U relative, U extent, U window) {
    const L i = index1() / 32;
    const U lane = threadIdx.x % 32;
    if (i >= (L) heads * seen * n) return;
    const L row = i / seen;
    const U t = i % seen, h = row % heads, last = seen - n + (U) (row / heads);
    if (t > last) return;
    const U away = last - t;
    if (window && away >= window) { if (lane == 0) p[i] = -INFINITY; return; }
    const float *key = keys + ((L) t * kv_heads + h / (heads / kv_heads)) * head;
    q += row * head;
    double sum = 0, near = 0;
    for (U j = lane; j < head; j += 32) sum += (double) q[j] * key[j];
    if (away < extent) for (U j = lane; j < relative; j += 32) near += (double) bias[(L) away * relative + j] * r[row * relative + j];
    sum = warp_sum(sum);
    near = warp_sum(near);
    if (lane == 0) p[i] = (float) sum * (1.0f / sqrtf((float) head)) + ((float) near - sink[row]);
}

// Softmax of each row against one more score of zero, whose share is dropped. A block a row.
extern "C" __global__ void ink_softmax(float *p, U heads, U seen, U n) {
    __shared__ double part[BLOCK / 32];
    const L row = blockIdx.x;
    const U me = threadIdx.x;
    if (row >= (L) heads * n || blockDim.x != BLOCK) return;
    const U cells = seen - n + (U) (row / heads) + 1;
    p += row * seen;
    float most = 0;
    for (U t = me; t < cells; t += BLOCK) most = fmaxf(most, p[t]);
    for (int d = 16; d; d >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, d));
    if (me % 32 == 0) part[me / 32] = most;
    __syncthreads();
    most = (float) fmax(fmax(part[0], part[1]), fmax(part[2], part[3]));
    __syncthreads();
    double sum = 0;
    for (U t = me; t < cells; t += BLOCK) { p[t] = expf(p[t] - most); sum += p[t]; }
    sum = warp_sum(sum);
    if (me % 32 == 0) part[me / 32] = sum;
    __syncthreads();
    const float inv = (float) (1.0 / (part[0] + part[1] + part[2] + part[3] + (double) expf(-most)));
    for (U t = me; t < cells; t += BLOCK) p[t] *= inv;
}

// a and b side by side for each token: the input of a looped layer's gates.
extern "C" __global__ void ink_pair(const float *a, const float *b, float *out, U e, U n) {
    const L i = index1();
    if (i >= (L) 2 * n * e) return;
    const U t = i / (2 * e), j = i % (2 * e);
    out[i] = j < e ? a[(L) t * e + j] : b[(L) t * e + j - e];
}

// out = (x - tanh(forget) * x) + tanh(gain) * message.
extern "C" __global__ void ink_steer(const float *x, const float *message, const float *forget, const float *gain, float *out, L count) {
    const L i = index1();
    if (i < count) out[i] = (x[i] - tanhf(forget[i]) * x[i]) + tanhf(gain[i]) * message[i];
}

// out = a + b, or a copy of a where b is null.
extern "C" __global__ void ink_add(const float *a, const float *b, float *out, L count) {
    const L i = index1();
    if (i < count) out[i] = b ? a[i] + b[i] : a[i];
}

// Each token's `k` experts by sigmoid plus bias, best first, ties to the lower id. The shares leave
// the bias out and add up to `total`. A block a token.
extern "C" __global__ void ink_pick(const float *logits, const float *bias, U *ids, float *share, U count, U k, U n, float total) {
    const L t = blockIdx.x;
    if (t >= n || k > ROWS || blockDim.x != BLOCK) return;
    logits += t * count;
    ids += t * k;
    share += t * k;
    for (U i = threadIdx.x; i < count; i += BLOCK) {
        const float v = sigmoid(logits[i]) + bias[i];
        U rank = 0;
        for (U j = 0; j < count && rank < k; ++j) {
            const float o = sigmoid(logits[j]) + bias[j];
            rank += o > v || (o == v && j < i);
        }
        if (rank < k) ids[rank] = i;
    }
    __syncthreads();
    if (threadIdx.x) return;
    double sum = 0;
    for (U i = 0; i < k; ++i) sum += sigmoid(logits[ids[i]]);
    const float all = (float) sum + 1e-20f;
    for (U i = 0; i < k; ++i) share[i] = sigmoid(logits[ids[i]]) / all * total;
}

// gate = beta * tanh(gate / beta) * sigmoid(gate) * linear * tanh(up / linear), after both rows
// took their expert's scale. A route has `width` values.
extern "C" __global__ void ink_situ(float *gate, const float *up, const float *scale, const U *ids, U width, U routes, float beta, float linear) {
    const L i = index1();
    if (i >= (L) width * routes) return;
    const float s = scale[ids[i / width]], g = gate[i] * s, u = up[i] * s;
    gate[i] = tanhf(g * (1.0f / beta)) * beta * sigmoid(g) * (tanhf(u * (1.0f / linear)) * linear);
}
