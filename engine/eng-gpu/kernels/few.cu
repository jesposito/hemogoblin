// Products of 2 to 24 vectors through llama.cpp b13707's few-row kernel. See NOTICE.
// upstream.py stages the unchanged kernel and packer bodies as inline device functions.
#include "mmq-few.cu"
#include "few-pack.cuh"

using U = unsigned;

// q holds ceil(n/8) groups of eight vectors, 9*k bytes each. SUMS as Q4_K and Q5_K need them.
#define PACK(TAG, LAYOUT, ORDER) \
extern "C" __global__ __launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE_MMQ) void few_pack_##TAG(const float *x, void *q, U k, U n) { \
    quantize_mmq_few_q8_1<float, LAYOUT, false, ORDER>(x, q, k, k, 0, 0, n, 1); \
}
PACK(0, MMQ_Q8_1_DS_LAYOUT_D4, false)
PACK(1, MMQ_Q8_1_DS_LAYOUT_DS4, false)
// NVFP4 holds the values i and i + 8 of 16 in a byte.
PACK(2, MMQ_Q8_1_DS_LAYOUT_D4, true)
static_assert(MMQ_FEW_NCOLS == 8 && MMQ_FEW_Q8_1_INT4*sizeof(int4) == 9*QK_K);

// GROUPS of eight vectors, TILES of 16 rows a block. The driver passes SHARED bytes and
// keeps k a multiple of 256*UNITS.
#define FEW(TAG, TYPE, GROUPS, TILES, UNITS, SHARED) \
extern "C" __global__ __launch_bounds__(128) void few_##TAG##_##GROUPS##_##TILES( \
        const char *w, const int4 *q, float *y, U rows, U k, U n) { \
    static_assert(mmq_few_nunits_stage(TYPE, GROUPS, TILES, false) == UNITS); \
    static_assert(mmq_few_nbytes_shared(TYPE, GROUPS, TILES, false) == SHARED); \
    mul_mat_q_few<TYPE, GROUPS, TILES, false, false>(w, q, nullptr, nullptr, y, k/QK_K, rows, n, \
        int64_t(k/QK_K)*mmq_few_unit_size(TYPE), rows, 1, 0, 0, 1, 0, 0, true, nullptr, GGML_TYPE_F32); \
}
FEW(12, GGML_TYPE_Q4_K, 1, 1, 2, 36864)
FEW(12, GGML_TYPE_Q4_K, 1, 2, 1, 36864)
FEW(12, GGML_TYPE_Q4_K, 2, 1, 2, 36864)
FEW(12, GGML_TYPE_Q4_K, 2, 2, 1, 36864)
FEW(12, GGML_TYPE_Q4_K, 3, 1, 1, 18432)
FEW(13, GGML_TYPE_Q5_K, 1, 1, 2, 45056)
FEW(13, GGML_TYPE_Q5_K, 1, 2, 1, 45056)
FEW(13, GGML_TYPE_Q5_K, 2, 1, 2, 45056)
FEW(13, GGML_TYPE_Q5_K, 2, 2, 1, 45056)
FEW(13, GGML_TYPE_Q5_K, 3, 1, 1, 22528)
FEW(14, GGML_TYPE_Q6_K, 1, 1, 1, 46080)
FEW(14, GGML_TYPE_Q6_K, 2, 1, 1, 46080)
FEW(14, GGML_TYPE_Q6_K, 3, 1, 1, 46080)
FEW(40, GGML_TYPE_NVFP4, 1, 1, 2, 36864)
FEW(40, GGML_TYPE_NVFP4, 1, 2, 1, 36864)
FEW(40, GGML_TYPE_NVFP4, 2, 1, 2, 36864)
FEW(40, GGML_TYPE_NVFP4, 2, 2, 1, 36864)
FEW(40, GGML_TYPE_NVFP4, 3, 1, 1, 18432)
