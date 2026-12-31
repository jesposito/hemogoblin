#pragma once
#include "weight.cuh"
#include "vector.cuh"

// One token, up to five independent weight matrices. Each descriptor
// contains the first excluded output row and the GGML kind in its low
// byte. A warp does one row. Select the same sum order as
// batched_rows(.Warp) or vector_rows for the corresponding batch.
template<bool Vector>
static __device__ __forceinline__ void many(
        const float *x, float *y, U k,
        const Byte *w0, U d0, const Byte *w1, U d1, const Byte *w2, U d2,
        const Byte *w3, U d3, const Byte *w4, U d4) {
    const U i = index1()/32;
    const Byte *w;
    U row, kind;
    if (i < (d0>>8))      { w=w0; row=i;          kind=d0&255; }
    else if (i < (d1>>8)) { w=w1; row=i-(d0>>8);  kind=d1&255; }
    else if (i < (d2>>8)) { w=w2; row=i-(d1>>8);  kind=d2&255; }
    else if (i < (d3>>8)) { w=w3; row=i-(d2>>8);  kind=d3&255; }
    else if (i < (d4>>8)) { w=w4; row=i-(d3>>8);  kind=d4&255; }
    else return;
    float result = Vector ? vector_dot(w, row*k, x, k, kind) : dot(w, row*k, x, k, kind);
    if (threadIdx.x % 32 == 0) y[i] = result;
}

extern "C" __global__ void project_many(
        const float *x, float *y, U k,
        const Byte *w0, U d0, const Byte *w1, U d1, const Byte *w2, U d2,
        const Byte *w3, U d3, const Byte *w4, U d4) {
    many<false>(x, y, k, w0, d0, w1, d1, w2, d2, w3, d3, w4, d4);
}

extern "C" __global__ void vector_many(
        const float *x, float *y, U k,
        const Byte *w0, U d0, const Byte *w1, U d1, const Byte *w2, U d2,
        const Byte *w3, U d3, const Byte *w4, U d4) {
    many<true>(x, y, k, w0, d0, w1, d1, w2, d2, w3, d3, w4, d4);
}
