// One vector through llama.cpp b13707's row kernels. See NOTICE.
// upstream.py stages the unchanged kernel body as an inline device function.
#include "mmvq.cu"

using U = unsigned;
static constexpr uint3 unit{1, 0, 1};

template<ggml_type T>
static __device__ __forceinline__ void one(const void *w, const block_q8_1 *q, float *y, U rows, U k) {
    mul_mat_vec_q<T, 1, false>(w, q, nullptr, {}, y, GGML_TYPE_F32, k, rows, unit,
        k/ggml_cuda_type_traits<T>::qk, k/QK8_1, rows, unit, 0, 0, 0, unit, 0, 0, 0, 0);
}

// ROWS is the number of rows a block computes. The driver sizes the grid from it.
#define ONE(TAG, TYPE, ROWS) \
extern "C" __global__ __launch_bounds__(128) void one_##TAG( \
        const void *w, const block_q8_1 *q, float *y, U rows, U k) { \
    static_assert(calc_nwarps(TYPE, 1, get_device_table_id()) == 4); \
    static_assert(calc_rows_per_block(TYPE, 1, get_device_table_id()) == ROWS); \
    one<TYPE>(w, q, y, rows, k); \
}
ONE(8, GGML_TYPE_Q8_0, 1)
ONE(11, GGML_TYPE_Q3_K, 2)
ONE(12, GGML_TYPE_Q4_K, 1)
ONE(20, GGML_TYPE_IQ4_NL, 1)
