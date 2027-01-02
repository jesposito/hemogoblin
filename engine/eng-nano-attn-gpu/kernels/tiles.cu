// Fast mode's key, value and indexer rows for many tokens: the 64 x 64 BF16 tile of
// eng-q4-ple-gpu, and the step that stores floats as the cache keeps them. Refresh with `make tiles`.
#include "bf16.cu"
#include "bf16.cuh"

// Four matrices in one launch: a tile takes as long alone as beside a hundred others.
// Keys and values are stored as the cache keeps them. `groups` is tokens / 64.
extern "C" __global__ void __launch_bounds__(128) nattn_four(const H *wk, const H *wv, const H *wi, const H *wq, const float *x, const float *xq,
    H *keys, H *values, float *index, float *query, U rows, U index_rows, U query_rows, U k, U groups) {
    const U part = groups * (rows / 64), third = groups * (index_rows / 64);
    U b = blockIdx.x;
    const H *w = wk;
    H *code = keys;
    float *out = nullptr;
    if (b >= 2 * part + third) { b -= 2 * part + third; w = wq; x = xq; code = nullptr; out = query; rows = query_rows; }
    else if (b >= 2 * part) { b -= 2 * part; w = wi; code = nullptr; out = index; rows = index_rows; }
    else if (b >= part) { b -= part; w = wv; code = values; }
    tile(b, w, x, rows, k, [=](unsigned long long i, float v) { if (code) code[i] = to_bf16(v); else out[i] = v; });
}

extern "C" __global__ void nattn_store(const float *x, H *out, U n) {
    const U i = blockIdx.x * 128 + threadIdx.x;
    if (i < n) out[i] = to_bf16(x[i]);
}
