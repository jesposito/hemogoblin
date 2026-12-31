// One token with a fused gate/up bank. The row products come from
// llama.cpp 050ee92d04c2, staged by upstream.py (MIT, see NOTICE).
#include "mmvq.cu"

using U = unsigned;
static constexpr uint3 unit{1, 0, 1};

// The b13707 Q8_1 packer uses the sum of the rounded codes times d.
// Both inputs have a whole number of groups of 32.
static __device__ __forceinline__ void pack_group(float v, block_q8_1 *q, U i) {
    const float d = warp_reduce_max<32>(fabsf(v)) / 127.0f;
    const int code = d == 0.f ? 0 : (int)roundf(v/d);
    const int sum = warp_reduce_sum<32>(code);
    q[i/32].qs[i%32] = (int8_t)code;
    if (i%32 == 0) q[i/32].ds = make_half2(d, d * sum);
}

extern "C" __global__ __launch_bounds__(256)
void expert_pack(const float *x, block_q8_1 *q, U k) {
    const U i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < k) pack_group(x[i], q, i);
}

// One y block per chosen expert. Preserve the router's order and ignore
// missing slots before touching the weights. Q8_1 storage has no row padding.
template<ggml_type T, bool Down>
static __device__ __forceinline__ void routed_mv(const void *w, const block_q8_1 *q, float *y,
        const int *ids, U banks, U rows, U k) {
    if ((U)ids[blockIdx.y] >= banks) return;
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int qi = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = get_vdr_mmvq(T);
    static_assert(calc_nwarps(T, 1, get_device_table_id()) == 4);
    static_assert(calc_rows_per_block(1, get_device_table_id(), true, 4) == 4);
    const U stride = k/qk;
    if (Down) q += blockIdx.y*(k/QK8_1);
    // Same crossover as should_use_small_k on Ampere in b13707.
    if (stride <= 4 * (vdr * 32 / qi)) {
        mul_mat_vec_q<T,1,false,true>(w, q, ids, {}, y, k, unit, stride, k/QK8_1, rows,
            unit, rows*stride, 0, rows, unit, 0, 0, 0, 0);
    } else {
        mul_mat_vec_q<T,1,false,false>(w, q, ids, {}, y, k, unit, stride, k/QK8_1, rows,
            unit, rows*stride, 0, rows, unit, 0, 0, 0, 0);
    }
}

#define PRODUCT(NAME, TYPE, DOWN) \
extern "C" __global__ __launch_bounds__(128) void NAME(const void *w, const block_q8_1 *q, \
    float *y, const int *ids, U banks, U rows, U k) { routed_mv<TYPE, DOWN>(w,q,y,ids,banks,rows,k); }

PRODUCT(expert_gate_up, GGML_TYPE_Q4_K, false)
PRODUCT(expert_down_7, GGML_TYPE_Q5_1, true)
PRODUCT(expert_down_8, GGML_TYPE_Q8_0, true)

// Same GELU as routed_geglu. Pack each warp's hidden values for down.
extern "C" __global__ __launch_bounds__(128)
void expert_geglu_pack(float *a, block_q8_1 *q, const U *ids, U banks, U ff) {
    const U slot = blockIdx.y;
    const U j = blockIdx.x * blockDim.x + threadIdx.x;
    if (ids[slot] >= banks || j >= ff) return;
    float *g = a + slot*2*ff + j;
    float x = *g;
    if (x <= -10.f) x = 0;
    else if (x < 10.f) {
        const float h = __half2float(__float2half_rn(x));
        const float z = 0.7978845608028654f * h * (1.f + 0.044715f * h * h);
        x = __half2float(__float2half_rn(0.5f * h * (1.f + tanhf(z))));
    }
    const float v = x * g[ff];
    *g = v;
    pack_group(v, q, slot*ff+j);
}
