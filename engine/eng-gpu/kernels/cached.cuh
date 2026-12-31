#pragma once

// Keep the 16 inputs and gains of each lane live across the reduction.
// The shared steps combine lanes 64 and 32 apart. The warp then handles
// distances 16 through 1 in the same order as run_rms.
extern "C" __global__ void rms_2048(const float *x, const void *gain,
                                    float *out, U n, float eps, U kind) {
    if (n != 2048) return;
    constexpr int width = 2048;
    constexpr int count = width / 128;
    const U lane = threadIdx.x;
    const U offset = blockIdx.x * width + lane;
    float v[count], w[count];
    #pragma unroll
    for (int j = 0; j < count; ++j) {
        v[j] = x[offset + 128*j];
        w[j] = weight(gain, lane + 128*j, kind == 30 ? 30 : kind == 1);
    }
    double s = 0;
    #pragma unroll
    for (int j = 0; j < count; ++j) s += double(__fmul_rn(v[j],v[j]));
    __shared__ double sums[128];
    __shared__ float factor;
    sums[lane] = s;
    __syncthreads();
    if (lane < 32) {
        double t = (sums[lane] + sums[lane+64]) + (sums[lane+32] + sums[lane+96]);
        #pragma unroll
        for (int d = 16; d; d >>= 1) t += __shfl_down_sync(mask,t,d);
        if (!lane) factor = 1.f / sqrtf(float(t / width) + eps);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < count; ++j) out[offset + 128*j] = v[j] * factor * w[j];
}
