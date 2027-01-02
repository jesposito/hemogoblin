// Fast mode's BF16 PLE projections: the 64 x 64 tile of eng-gpu/kernels/hgemm.cuh (from
// exllamav3, MIT: see eng-gpu/NOTICE) with BF16 factors. Refresh with `make bf16-ptx`.
using U = unsigned;
using H = unsigned short;

static __device__ __forceinline__ U at(const void *p) { return static_cast<U>(__cvta_generic_to_shared(p)); }
static __device__ __forceinline__ void load4(U *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at(p)));
}
static __device__ __forceinline__ void mul(float *s, const U *a, const U *b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Nearest BF16, ties to even. Any NaN becomes the plain one: rounding could carry it to zero.
static __device__ __forceinline__ H brain(float v) {
    const U b = __float_as_uint(v);
    return v != v ? H(0x7fc0) : H((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

struct __align__(16) Panel { H w[64][40], x[64][40]; };

static __device__ __forceinline__ void stage(Panel &p, const H *w, const float *x, U k) {
    #pragma unroll
    for (U i = threadIdx.x; i < 64 * 4; i += 128)
        *reinterpret_cast<uint4 *>(&p.w[i / 4][i % 4 * 8]) = *reinterpret_cast<const uint4 *>(w + i / 4 * k + i % 4 * 8);
    #pragma unroll
    for (U i = threadIdx.x; i < 64 * 8; i += 128) {
        const float4 v = *reinterpret_cast<const float4 *>(x + i / 8 * k + i % 8 * 4);
        H *to = &p.x[i / 8][i % 8 * 4];
        to[0] = brain(v.x); to[1] = brain(v.y); to[2] = brain(v.z); to[3] = brain(v.w);
    }
}

// W x for 64 rows and 64 tokens, tile `block` of them: put(token * rows + row, value).
template<class Put>
static __device__ __forceinline__ void tile(U block, const H *w, const float *x, U rows, U k, Put put) {
    __shared__ Panel p[2];
    const U bt = block / (rows / 64) * 64, br = block % (rows / 64) * 64;
    const U warp = threadIdx.x / 32, lane = threadIdx.x % 32, wr = warp % 2 * 32, wt = warp / 2 * 32;
    w += (unsigned long long) br * k;
    x += (unsigned long long) bt * k;
    float acc[2][4][4] = {};
    stage(p[0], w, x, k);
    for (U pos = 0; pos < k; pos += 32) {
        const U slot = pos / 32 % 2;
        __syncthreads();
        if (pos + 32 < k) stage(p[slot ^ 1], w + pos + 32, x + pos + 32, k);
        #pragma unroll
        for (U h = 0; h < 2; ++h) {
            U a[2][4], b[2][4];
            #pragma unroll
            for (U i = 0; i < 2; ++i) {
                load4(a[i], &p[slot].w[wr + 16 * i + lane % 16][16 * h + 8 * (lane / 16)]);
                load4(b[i], &p[slot].x[wt + 16 * i + lane % 8 + 8 * (lane / 16)][16 * h + 8 * (lane / 8 % 2)]);
            }
            #pragma unroll
            for (U i = 0; i < 2; ++i) {
                #pragma unroll
                for (U j = 0; j < 4; ++j) mul(acc[i][j], a[i], b[j / 2] + 2 * (j % 2));
            }
        }
    }
    #pragma unroll
    for (U i = 0; i < 2; ++i) {
        #pragma unroll
        for (U j = 0; j < 4; ++j) {
            #pragma unroll
            for (U h = 0; h < 4; ++h)
                put((unsigned long long) (bt + wt + 8 * j + 2 * (lane % 4) + h % 2) * rows + br + wr + 16 * i + lane / 4 + 8 * (h / 2), acc[i][j][h]);
        }
    }
}

// y[token][row] = W x for whole groups of 64 rows and 64 tokens.
extern "C" __global__ void __launch_bounds__(128) ple_tile(const H *w, const float *x, float *y, U rows, U k) {
    tile(blockIdx.x, w, x, rows, k, [=](unsigned long long i, float v) { y[i] = v; });
}
