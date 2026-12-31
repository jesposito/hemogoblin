// Prepare split-pair rotary inputs for the existing adjacent-pair kernels.
// Interleave both Q and K, so their dot product and the cache use the same
// permutation. V stays in its original order.
extern "C" __global__ void split_heads(float *q, float *k, float *v,
        const float *qparam, const float *kparam, const float *vbias,
        U head, U queries, U banks, U norm, float eps) {
    const U group = queries + (vbias ? 2 * banks : banks);
    const U token = blockIdx.x / group;
    const U which = blockIdx.x % group;
    const bool query = which < queries;
    const bool value = which >= queries + banks;
    const U lane = threadIdx.x;
    const U index = query ? which : which - queries - (value ? banks : 0);
    const U start = (token * (query ? queries : banks) + index) * head;
    if (value) {
        for (U i = lane; i < head; i += 128) v[start+i] += vbias[index*head+i];
        return;
    }
    float *x = (query ? q : k) + start;
    const float *p = query ? qparam : kparam;
    const U half_width = head / 2;
    float a = 0, b = 0;
    if (lane < half_width) {
        a = x[lane];
        b = x[lane+half_width];
    }
    // Every thread must finish reading before any thread permutes in place.
    __syncthreads();
    if (norm) {
        __shared__ double square[128];
        square[lane] = double(a*a) + double(b*b);
        __syncthreads();
        for (U stride = 64; stride; stride >>= 1) {
            if (lane < stride) square[lane] += square[lane+stride];
            __syncthreads();
        }
        if (lane < half_width) {
            float scale = 1.f / sqrtf(float(square[0] / head) + eps);
            a = a * scale * p[lane];
            b = b * scale * p[lane+half_width];
        }
    } else if (p && lane < half_width) {
        a += p[index*head+lane];
        b += p[index*head+lane+half_width];
    }
    if (lane < half_width) {
        x[2*lane] = a;
        x[2*lane+1] = b;
    }
}

// One warp owns a split-pair head. Preserve split_heads' F32 squares and
// F64 reduction tree, then rotate the two pairs before storing them.
extern "C" __global__ void split_rotate128(float *q, float *k, const float *qgain,
        const float *kgain, const float *angles, U queries, U banks, U batch, float eps) {
    const U warp = index1() / 32, lane = threadIdx.x % 32;
    const U count = queries * batch;
    const bool query = warp < count;
    const U index = query ? warp : warp - count;
    if (!query && index >= banks * batch) return;
    float *x = (query ? q : k) + index * 128;
    const float *gain = query ? qgain : kgain;
    const float2 *table = reinterpret_cast<const float2 *>(angles) + (index / (query ? queries : banks)) * 64;
    const float a = x[lane], b = x[lane+64], c = x[lane+32], d = x[lane+96];
    const double lo = double(a*a) + double(b*b);
    const double hi = double(c*c) + double(d*d);
    double sum = lo + hi;
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        sum += __shfl_xor_sync(mask, sum, delta);
    const float scale = 1.f / sqrtf(float(sum / 128.0) + eps);
    const float left[2] = {a,c}, right[2] = {b,d};
    __syncwarp();
    #pragma unroll
    for (U j = 0; j < 2; ++j) {
        const U i = lane + 32*j;
        const float2 cs = table[i];
        const float l = left[j] * scale * gain[i];
        const float r = right[j] * scale * gain[i+64];
        reinterpret_cast<float2 *>(x)[i] = make_float2(l*cs.x - r*cs.y, l*cs.y + r*cs.x);
    }
}
