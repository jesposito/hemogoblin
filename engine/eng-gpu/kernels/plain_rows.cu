// vector_rows for plain 32-bit weights with a warp for four rows and eight tokens, so a row is read once
// for eight of them. Every output keeps dot()'s lanes, order of sums and shuffles, and so its bits.
#include "weight.cuh"

extern "C" __global__ void plain_rows(const float *__restrict__ w, const float *__restrict__ x, float *__restrict__ y, U rows, U k, U batch) {
    constexpr U R = 4, T = 8;
    const U warp = index1() / 32, lane = threadIdx.x % 32, groups = (rows + R - 1) / R;
    const U row = warp % groups * R, first = warp / groups * T;
    if (first >= batch || k % 32) return;
    // A row or token past the end reads the last one and stores nothing.
    const float *a[R], *b[T];
    float sum[R][T];
    #pragma unroll
    for (U r = 0; r < R; ++r) a[r] = w + min(row + r, rows - 1) * static_cast<unsigned long long>(k);
    #pragma unroll
    for (U t = 0; t < T; ++t) b[t] = x + min(first + t, batch - 1) * static_cast<unsigned long long>(k);
    #pragma unroll
    for (U r = 0; r < R; ++r) for (U t = 0; t < T; ++t) sum[r][t] = 0;
    #pragma unroll 1
    for (U j = lane; j < k; j += 32) {
        float v[R], u[T];
        #pragma unroll
        for (U r = 0; r < R; ++r) v[r] = a[r][j];
        #pragma unroll
        for (U t = 0; t < T; ++t) u[t] = b[t][j];
        #pragma unroll
        for (U r = 0; r < R; ++r) {
            #pragma unroll
            for (U t = 0; t < T; ++t) sum[r][t] = __fmaf_rn(v[r], u[t], sum[r][t]);
        }
    }
    #pragma unroll
    for (U r = 0; r < R; ++r) {
        #pragma unroll
        for (U t = 0; t < T; ++t) {
            const float total = finish_dot(sum[r][t]);
            if (lane == 0 && row + r < rows && first + t < batch) y[(first + t) * static_cast<unsigned long long>(rows) + row + r] = total;
        }
    }
}
