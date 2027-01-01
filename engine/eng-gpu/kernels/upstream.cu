// Driver entry points for the pinned llama.cpp CUDA products. See NOTICE.
// upstream.py stages the unchanged kernel bodies as inline device functions.
#include "mmvq.cu"
#include "quantize.cu"

using U = unsigned;
static constexpr uint3 one{1, 0, 1};

extern "C" __global__ __launch_bounds__(256) void pack_mv(
        const float *x, void *q, U k, U n) {
    quantize_q8_1(x, q, k, k, 0, 0, k, n, one);
}

extern "C" __global__ __launch_bounds__(128) void pack_mm(
        const float *x, void *q, U k, U n, U sums) {
    if (sums) {
        quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>(x, nullptr, q, k, k, 0, 0, k, n, 1);
    } else {
        // Keep the input bound and stride unpadded. The stock packer
        // fills the unused portion of the last 128-value panel with zeros.
        const U packed = (k + 127)/128*128;
        quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>(x, nullptr, q, k, k, 0, 0, packed, n, 1);
    }
}

// The bank stride is in bytes. Adjust pointers here so a missing bank leaves
// the destination unchanged and no ggml index can wrap on a large bank.
template<ggml_type T, int N>
static __device__ __forceinline__ void mv(const char *w, const block_q8_1 *q, float *y,
        U rows, U k, const U *ids, U banks, U fan, unsigned long long stride) {
    static_assert(calc_nwarps(T, N, get_device_table_id()) == (N == 1 ? 4 : 2));
    static_assert(calc_rows_per_block(N, get_device_table_id()) == (N == 1 ? 1 : 2));
    if constexpr (N == 1) {
        const U i = blockIdx.y;
        const U bank = ids ? ids[i] : 0;
        if (bank >= banks) return;
        w += stride * bank;
        q += i / fan * (k / QK8_1);
        y += i * rows;
    }
    // Blocks in a row of weights: 256 values each, or 64 in NVFP4.
    constexpr U depth = ggml_cuda_type_traits<T>::qk;
    // Same one-column small-K exception list as mmvq.cu on Ampere.
    // Four rows must be readable, including the final block.
    if constexpr (N == 1 && T != GGML_TYPE_IQ3_XXS && T != GGML_TYPE_IQ3_S) {
        if (gridDim.x != rows) {
            mul_mat_vec_q<T, N, false, true>(w, q, nullptr, {}, y, k, one, k/depth, k/QK8_1, rows,
                one, 0, 0, 0, one, 0, 0, 0, 0);
            return;
        }
    }
    mul_mat_vec_q<T, N, false>(w, q, nullptr, {}, y, k, one, k/depth, k/QK8_1, rows,
        one, 0, 0, 0, one, 0, 0, 0, 0);
}

// Match the single-vector SwiGLU branch of the pinned MMVQ kernel.
// The ordinary matrix is up. The gate uses the same block layout.
template<ggml_type T>
static __device__ __forceinline__ void paired(const char *gate, const char *up,
        const block_q8_1 *q, float *y, U rows, U k) {
    static_assert(calc_nwarps(T, 1, get_device_table_id()) == 4);
    static_assert(calc_rows_per_block(1, get_device_table_id()) == 1);
    ggml_cuda_mm_fusion_args_device f{};
    f.gate = gate;
    f.glu_op = GGML_GLU_OP_SWIGLU;
    constexpr U depth = ggml_cuda_type_traits<T>::qk;
    mul_mat_vec_q<T, 1, true>(up, q, nullptr, f, y, k, one, k/depth, k/QK8_1, rows,
        one, 0, 0, 0, one, 0, 0, 0, 0);
}
#define PAIR(TAG, TYPE) \
extern "C" __global__ __launch_bounds__(128) void gg_pair_##TAG( \
        const char *gate, const char *up, const block_q8_1 *q, float *y, U rows, U k) { \
    paired<TYPE>(gate, up, q, y, rows, k); \
}
PAIR(12, GGML_TYPE_Q4_K)
PAIR(13, GGML_TYPE_Q5_K)
PAIR(20, GGML_TYPE_IQ4_NL)
PAIR(23, GGML_TYPE_IQ4_XS)

// With fewer output tiles than processors, partition the input as well.
// A partial block writes its last tile to scratch for the reduction below.
// Fast division triples have the same representation as init_fastdiv_values.
template<ggml_type T, int X, bool Tail>
static __device__ __forceinline__ void mm(const char *w, const int *q, float *y, U rows, U k, U n,
        uint3 depth, uint3 ntx, float *partials) {
    static_assert(MMQ_ITER_K == 256 && MMQ_ITER_K % ggml_cuda_type_traits<T>::qk == 0);
    static_assert(get_mmq_y_device() == 128 && mmq_get_nwarps_device() == 8);
    static_assert(128*mmq_get_mma_tile_x_k(T)*4 + X*4 +
        ((X*sizeof(block_q8_1_mmq)+1023)/1024)*1024 <= (X == 128 ? 57856 : 49152));
    mul_mat_q<T, X, Tail>(w, q, nullptr, nullptr, y, partials, depth, rows, n, depth.z, n, rows,
        one, one, 0, 0, 0, one, one, 0, 0, 0, ntx);
}

#define ONE(TAG, TYPE) \
extern "C" __global__ __launch_bounds__(128) void gg_mv1_##TAG( \
        const char *w, const block_q8_1 *q, float *y, U rows, U k, const U *ids, U banks, U fan, unsigned long long stride) { \
    mv<TYPE, 1>(w, q, y, rows, k, ids, banks, fan, stride); \
}

#define MANY(TAG, TYPE, X) \
extern "C" __global__ __launch_bounds__(64) void gg_mv8_##TAG( \
        const char *w, const block_q8_1 *q, float *y, U rows, U k) { \
    mv<TYPE, 8>(w, q, y, rows, k, nullptr, 1, 1, 0); \
}

#define TILE_IMPL(TAG, TYPE, X, TAIL) \
extern "C" __global__ __launch_bounds__(256) void gg_mm_##TAG( \
        const char *w, const int *q, float *y, U rows, U k, U n, U mul, U shift, U mx, U sx, U tiles, float *partials) { \
    mm<TYPE, X, TAIL>(w, q, y, rows, k, n, {mul, shift, k/ggml_cuda_type_traits<TYPE>::qk}, {mx, sx, tiles}, partials); \
}

// The fixup only needs the tile dimensions and the number of blocks per
// 256-weight iteration. Always check the last row and column of the tile.
#define FIXUP(NAME, TYPE, X) \
extern "C" __global__ __launch_bounds__(128) void NAME( \
        float *y, float *partials, U rows, U k, U n, U mul, U shift, U mx, U sx, U tiles) { \
    mul_mat_q_stream_k_fixup<TYPE, X, true>(nullptr, nullptr, y, partials, \
        {mul, shift, k/ggml_cuda_type_traits<TYPE>::qk}, rows, n, rows, one, 0, one, 0, {mx, sx, tiles}); \
}
FIXUP(gg_fix8, GGML_TYPE_Q8_0, 64)
FIXUP(gg_fix64, GGML_TYPE_Q4_K, 64)
FIXUP(gg_fix128, GGML_TYPE_Q4_K, 128)
FIXUP(gg_fix128_nl, GGML_TYPE_IQ4_NL, 128)
FIXUP(gg_fix32, GGML_TYPE_IQ2_S, 32)

#define TILE(TAG, TYPE, X) TILE_IMPL(TAG, TYPE, X, false)
TILE_IMPL(tail_8, GGML_TYPE_Q8_0, 64, true)
TILE_IMPL(tail_12, GGML_TYPE_Q4_K, 64, true)
TILE_IMPL(tail_13, GGML_TYPE_Q5_K, 64, true)

#define PRODUCT(TAG, TYPE, X) ONE(TAG, TYPE) MANY(TAG, TYPE, X) TILE(TAG, TYPE, X)

TILE(8, GGML_TYPE_Q8_0, 64)
TILE(wide_8, GGML_TYPE_Q8_0, 128)
TILE_IMPL(wide_tail_8, GGML_TYPE_Q8_0, 128, true)
ONE(11, GGML_TYPE_Q3_K)
ONE(13, GGML_TYPE_Q5_K)
TILE(11, GGML_TYPE_Q3_K, 32)
TILE(wide_12, GGML_TYPE_Q4_K, 128)
TILE_IMPL(wide_tail_12, GGML_TYPE_Q4_K, 128, true)
TILE(wide_13, GGML_TYPE_Q5_K, 128)
TILE_IMPL(wide_tail_13, GGML_TYPE_Q5_K, 128, true)
TILE(wide_23, GGML_TYPE_IQ4_XS, 128)
TILE(20, GGML_TYPE_IQ4_NL, 64)
TILE(wide_20, GGML_TYPE_IQ4_NL, 128)
MANY(12, GGML_TYPE_Q4_K, 64)
TILE(12, GGML_TYPE_Q4_K, 64)
TILE(13, GGML_TYPE_Q5_K, 64)
PRODUCT(14, GGML_TYPE_Q6_K, 64)
TILE(wide_14, GGML_TYPE_Q6_K, 128)
PRODUCT(18, GGML_TYPE_IQ3_XXS, 64)
PRODUCT(21, GGML_TYPE_IQ3_S, 64)
PRODUCT(22, GGML_TYPE_IQ2_S, 32)
PRODUCT(23, GGML_TYPE_IQ4_XS, 64)
PRODUCT(40, GGML_TYPE_NVFP4, 32)

// Q8_0 inputs with two or four blocks after the last full 256-value panel.
// Adapted from load_tiles_q8_0 and mul_mat_q_process_tile in ggml-cuda/mmq.cuh
// at 050ee92d0 (MIT, see NOTICE). Leave the imported dot and stores intact.
static __device__ __forceinline__ void q8_panel(
        const int *q, int *a, int *b, float *sum, U n, U token, U group, int k0) {
    const U tid = threadIdx.y*32 + threadIdx.x;
    const int *src = q + (static_cast<unsigned long long>(group)*n + token)*MMQ_TILE_Y_K;
    // As for the full tiles, gg_space reserves the last activation
    // tile. Only tokens below n can reach the write-back.
    #pragma unroll
    for (U i=tid; i<64*MMQ_TILE_Y_K; i+=256) b[i] = src[i];
    __syncthreads();
    vec_dot_q8_0_q8_1_mma<64,128,MMQ_Q8_1_DS_LAYOUT_D4>(a,b,sum,k0);
    __syncthreads();
}

template<bool check, U tail>
static __device__ __forceinline__ void q8_half(
        const char *w, const int *q, float *dst, U rows, U k, U n) {
    static_assert(MMQ_TILE_NE_K == 32 && QI8_0 == 8 && QK8_0 == 32);
    static_assert(64*MMQ_TILE_Y_K % 256 == 0 && MMQ_TILE_Y_K*4 == sizeof(block_q8_1_mmq));
    static_assert(4*(64 + 64*MMQ_TILE_Y_K + 128*MMQ_MMA_TILE_X_K_Q8_0) <= 48384);
    if (k%256 != tail*32 || blockDim.x != 32 || blockDim.y != 8) return;
    const U token = blockIdx.x*64, row = blockIdx.y*128;
    if (row >= rows || token >= n) return;
    const U depth = k/32, tid = threadIdx.y*32 + threadIdx.x;
    const int last = min(127u, rows-row-1);
    extern __shared__ int ids[];
    int *b = ids + 64;
    int *a = b + 64*MMQ_TILE_Y_K;
    if (tid < 64) ids[tid] = tid;
    float sum[32] = {};
    const auto *base = reinterpret_cast<const block_q8_0 *>(w)
                     + static_cast<unsigned long long>(row)*depth;
    for (U g=0; g<depth-tail; g+=8) {
        load_tiles_q8_0<128,check>(reinterpret_cast<const char *>(base),a,g,last,depth);
        q8_panel(q,a,b,sum,n,token,g/4,0);
        q8_panel(q,a,b,sum,n,token,g/4+1,MMQ_TILE_NE_K);
    }
    // The mapped weight payload has no trailing padding. Form a pointer
    // only for blocks that exist, even for the last row of the matrix.
    #pragma unroll
    for (U i=threadIdx.y; i<128; i+=8) {
        const U pos = i*MMQ_MMA_TILE_X_K_Q8_0;
        const U block = threadIdx.x/QI8_0;
        int codes = 0;
        float scale = 0;
        if (block < tail) {
            const auto &src = base[(check ? min(i,U(last)) : i)*depth + depth-tail+block];
            codes = get_int_b2(src.qs,threadIdx.x%QI8_0);
            if (threadIdx.x%QI8_0 == 0) scale = src.d;
        }
        a[pos + threadIdx.x] = codes;
        if (threadIdx.x%QI8_0 == 0)
            reinterpret_cast<float *>(a)[pos + 2*MMQ_TILE_NE_K + block] = scale;
    }
    q8_panel(q,a,b,sum,n,token,(depth-tail)/4,0);
    mmq_write_back_mma<GGML_TYPE_Q8_0,64,128,check>(
        sum,ids,dst + static_cast<unsigned long long>(token)*rows + row,rows,last,min(63u,n-token-1));
}

extern "C" __global__ __launch_bounds__(256) void gg_mm_8_half(
        const char *w, const int *q, float *dst, U rows, U k, U n) {
    const bool full = rows%128 == 0 && n%64 == 0;
    if (k%256 == 64) {
        if (full) q8_half<false,2>(w,q,dst,rows,k,n);
        else q8_half<true,2>(w,q,dst,rows,k,n);
    } else {
        if (full) q8_half<false,4>(w,q,dst,rows,k,n);
        else q8_half<true,4>(w,q,dst,rows,k,n);
    }
}
