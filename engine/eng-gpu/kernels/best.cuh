#pragma once

static __device__ __forceinline__ void best_lane(float &v, U &id) {
    #pragma unroll
    for (int d=16; d; d/=2) {
        float b = __shfl_down_sync(mask,v,d);
        U j = __shfl_down_sync(mask,id,d);
        if (b > v || (b == v && j < id)) { v = b; id = j; }
    }
}

// First pass: one winner per block. Second pass: one thread per winner.
// Starting with ID 0 preserves the original behaviour for NaNs and ties.
extern "C" __global__ void best_index(const float *x, U n, U *out, const U *prior) {
    __shared__ float values[4];
    __shared__ U indices[4];
    U lane = threadIdx.x;
    float v = x[0];
    U id = 0;
    for (U i=index1(); i<n; i+=gridDim.x*128) {
        U j = prior ? prior[i] : i;
        float b = x[j];
        if (b > v) { v = b; id = j; }
    }
    best_lane(v,id);
    if (lane%32 == 0) { values[lane/32] = v; indices[lane/32] = id; }
    __syncthreads();
    if (lane < 32) {
        v = values[lane%4];
        id = indices[lane%4];
        best_lane(v,id);
        if (!lane) out[blockIdx.x] = id;
    }
}
