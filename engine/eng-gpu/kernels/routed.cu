// Routed SwiGLU and GEGLU over the two pinned llama.cpp kernels. See NOTICE.
// The compact arrays are ordered by physical bank. The original slot
// identifies both the output vector and its rank in the router's list.
#include "quantize.cu"
using U = unsigned;
struct Tile { U bank, start, count; };

// Storage in words: header (active slots and tiles), input indices,
// destination indices, then Tile records. A physical bank may be empty.
extern "C" __global__ void sort_routes(const U *ids, U *meta, U n, U banks, U fan) {
    __shared__ U count[256], first[256], tile[256];
    const U t = threadIdx.x;
    Tile *out = reinterpret_cast<Tile *>(meta + 2 + 2*n);
    count[t] = 0;
    __syncthreads();
    for (U i = t; i < n; i += 256) {
        if (ids[i] < banks) atomicAdd(count + ids[i], 1);
    }
    __syncthreads();
    if (t == 0) {
        U p = 0, q = 0;
        for (U j = 0; j < banks; ++j) {
            first[j] = p;
            tile[j] = q;
            p += count[j];
            q += (count[j] + 31)/32;
        }
        meta[0] = p;
        meta[1] = q;
    }
    __syncthreads();
    for (U i = 0; i < count[t]; i += 32) {
        out[tile[t] + i/32] = {t, first[t] + i, min(32u, count[t] - i)};
    }
    __syncthreads();
    for (U i = t; i < n; i += 256) {
        const U id = ids[i];
        if (id >= banks) continue;
        const U j = atomicAdd(first + id, 1);
        meta[2+j] = i/fan;
        meta[2+n+j] = i;
    }
}

// Float input and NVIDIA shuffle adapters for the 4066b9d quantizer.
constexpr int QK8_1_MMQ = 128;
static __device__ __forceinline__ float4 quantize_load4(const float *x, int64_t i) {
    return reinterpret_cast<const float4 *>(x)[i];
}
template<typename T> static __device__ __forceinline__ T ggml_cuda_shfl_xor(T x, int delta, int width) {
    return __shfl_xor_sync(0xffffffffu, x, delta, width);
}
#include "corrected.cuh"

extern "C" __global__ __launch_bounds__(128) void pack_routes(
        const float *x, const int *meta, void *q, U k, U stride, U n, U down, U sums) {
    if (blockIdx.x >= meta[0]) return;
    const int *ids = meta + 2 + (down ? n : 0);
    const U width = (k+255)/256*256; // columns from k on are stored as zeros
    if (sums) {
        // Affine correction, minimum times d * sum(q): Q4_K and Q5_K subtract theirs, Q5_1 adds its signed one.
        quantize_mmq_q8_1<float, MMQ_Q8_1_DS_LAYOUT_DS4, false>(x, ids, q, k,stride,0,0,width,n,1,1);
    } else {
        quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>(x, ids, q, k,stride,0,0,width,n,1);
    }
}

template<ggml_type T>
static __device__ __forceinline__ void run_tile(const char *w, const int *q, float *y,
        const U *meta, U rows, U k, U n, unsigned long long stride) {
    static_assert(get_mmq_y_device() == 128 && mmq_get_nwarps_device() == 8);
    static_assert(128*mmq_get_mma_tile_x_k(T)*4 + 32*4 +
        ((32*sizeof(block_q8_1_mmq)+1023)/1024)*1024 <= 48384);
    if (blockIdx.y >= meta[1]) return;
    const Tile a = reinterpret_cast<const Tile *>(meta+2+2*n)[blockIdx.y];
    extern __shared__ int ids_dst_shared[];
    const U j = threadIdx.x;
    if (threadIdx.y == 0) ids_dst_shared[j] = j < a.count ? meta[2+n+a.start+j] : 0;
    __syncthreads();
    const U row = 128*blockIdx.x;
    constexpr U qk = ggml_cuda_type_traits<T>::qk;
    mul_mat_q_process_tile<T,32,false,false>(w + stride*a.bank, row*(k/qk),
        q + a.start*(sizeof(block_q8_1_mmq)/sizeof(int)), ids_dst_shared, y+row,
        nullptr, k/qk, n, rows, rows-row-1, a.count-1, 0, (k+255)/256*(256/qk));
}

#define EXPERT(I,T) extern "C" __global__ __launch_bounds__(256) void tile_##I( \
        const char *w, const int *q, float *y, const U *meta, U rows, U k, U n, unsigned long long stride) { \
        run_tile<T>(w,q,y,meta,rows,k,n,stride); }
EXPERT(7,GGML_TYPE_Q5_1)
EXPERT(8,GGML_TYPE_Q8_0)
EXPERT(12,GGML_TYPE_Q4_K)
EXPERT(13,GGML_TYPE_Q5_K)
EXPERT(14,GGML_TYPE_Q6_K)
EXPERT(21,GGML_TYPE_IQ3_S)
EXPERT(23,GGML_TYPE_IQ4_XS)
EXPERT(18,GGML_TYPE_IQ3_XXS)

extern "C" __global__ void routed_swiglu(float *a, const float *b, const U *ids, U banks, U ff, U n) {
    const U i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < ff*n && ids[i/ff] < banks) a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
}

// Each slot holds ff gate values and then ff up values. Rounds the input and the
// GELU to half as gelu_gate in variant.cuh does.
extern "C" __global__ void routed_geglu(float *a, const U *ids, U banks, U ff, U n) {
    const U i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= ff*n || ids[i/ff] >= banks) return;
    float *g = a + 2ull*ff*(i/ff) + i%ff;
    float x = *g;
    if (x <= -10.f) x = 0;
    else if (x < 10.f) {
        const float h = __half2float(__float2half_rn(x));
        const float z = 0.7978845608028654f * h * (1.f + 0.044715f * h * h);
        x = __half2float(__float2half_rn(0.5f * h * (1.f + tanhf(z))));
    }
    *g = x * g[ff];
}
