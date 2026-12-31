#pragma once
using U = unsigned;
constexpr U mask = 0xffffffffu;

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float silu(float x) { return x / (1.f + expf(-x)); }

struct Channel {
    float a, b, c;
    float w0, w1, w2, w3;

    __device__ void load(const float *history, U d, const float *w, bool reset) {
        a = reset ? 0.f : history[0];
        b = reset ? 0.f : history[d];
        c = reset ? 0.f : history[2*d];
        w0 = w[0]; w1 = w[1]; w2 = w[2]; w3 = w[3];
    }
    __device__ float next(float x) {
        float y = a*w0 + b*w1 + c*w2 + x*w3;
        a = b; b = c; c = x;
        return silu(y);
    }
    __device__ void save(float *history, U d) {
        history[0] = a; history[d] = b; history[2*d] = c;
    }
};

// Each thread supplies one rounded square. Combine in double like forward.rms_norm.
__device__ inline double squares(float x, double *partial) {
    U i = threadIdx.x;
    double s = double(x*x);
    #pragma unroll
    for (U j = 16; j; j /= 2) s += __shfl_down_sync(mask, s, j);
    if (i % 32 == 0) partial[i / 32] = s;
    __syncthreads();
    double total = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    __syncthreads();
    return total;
}

// Fold each warp's 32 partial sums like the CPU's four SIMD accumulators.
// Only lane 0 needs the final value.
__device__ inline float finish(float s) {
    s += __shfl_down_sync(mask, s, 8);
    s += __shfl_down_sync(mask, s, 16);
    float result = s;
    #pragma unroll
    for (U j = 1; j < 8; ++j) result += __shfl_sync(mask, s, j);
    return result;
}

__device__ inline float inv_length(double sum, float eps, bool q35) {
    return 1.f / (q35 ? fmaxf(sqrtf(float(sum)), eps) : sqrtf(float(sum) + eps));
}

__device__ inline float sum8(const float *sums) {
    const float v = (sums[0]+sums[1]) + (sums[2]+sums[3]);
    float result = __shfl_sync(mask, v, 0, 8);
    #pragma unroll
    for (U j = 1; j < 8; ++j) result += __shfl_sync(mask, v, j, 8);
    return result;
}

extern "C" __global__ void delta_restore(const float *saved, float *state, U n) {
    U i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) state[i] = saved[i];
}
