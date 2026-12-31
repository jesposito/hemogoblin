// Fast mode's low-rank F32 products for the loop. Batches use the half-precision tile of
// eng-gpu/kernels/hgemm.cuh (from exllamav3, MIT: see eng-gpu/NOTICE); one token reads the
// weights in floats, four at a time. Refresh with `make quick`.
#include "weight.cuh"

// As in eng-gpu/kernels/fast.cu; the 64-row tile in hgemm.cuh needs it.
__device__ inline void fp_mma(float *s, U a, U b, U c, U d, U x, U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
}
#include "hgemm.cuh"

static __device__ __forceinline__ float lanes(float v) {
    #pragma unroll
    for (U bit = 16; bit; bit >>= 1) v += __shfl_xor_sync(mask, v, bit);
    return v;
}

static __device__ __forceinline__ float across(float v, float *part) {
    v = lanes(v);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    return part[0] + part[1] + part[2] + part[3];
}

// dense16::product over columns seg * SPAN onward of W only, so that a product with few rows
// spreads over many blocks. part[seg][token][row] gets each piece's sum.
#define SPAN 512u
extern "C" __global__ void quick_pieces(const float *w, const float *x, float *part, U rows, U k, U tokens) {
    using namespace dense16;
    __shared__ Panel<128> p[2];
    const U segs = k / SPAN, wide = rows / 128 * segs, rest = blockIdx.x % wide;
    const U bm = blockIdx.x / wide * 64, bn = rest / segs * 128, seg = rest % segs;
    if (bm >= tokens || blockDim.x != 128) return;
    const U warp = threadIdx.x / 32, lane = threadIdx.x % 32, wm = (warp / 2) * 32, wn = (warp % 2) * 64;
    const Byte *from = (const Byte *) (w + (unsigned long long) bn * k + seg * SPAN);
    const float *in = x + (unsigned long long) bm * k + seg * SPAN;
    float acc[2][8][4] = {};
    stage<false>(p[0], from, in, k, 0);
    for (U pos = 0; pos < SPAN; pos += 32) {
        const U slot = (pos / 32) % 2;
        __syncthreads();
        if (pos + 32 < SPAN) stage<false>(p[slot ^ 1], from, in, k, pos + 32);
        U a[2][2][4], b[2][4][4];
        #pragma unroll
        for (U h = 0; h < 2; ++h) {
            #pragma unroll
            for (U i = 0; i < 2; ++i) ldmatrix_x4(a[h][i], &p[slot].a[wm + 16 * i + lane % 16][16 * h + 8 * (lane / 16)]);
            #pragma unroll
            for (U j = 0; j < 4; ++j)
                ldmatrix_x4(b[h][j], &p[slot].b[wn + 16 * j + lane % 8 + 8 * (lane / 16)][16 * h + 8 * ((lane / 8) % 2)]);
        }
        #pragma unroll
        for (U i = 0; i < 2; ++i) {
            #pragma unroll
            for (U j = 0; j < 8; ++j) {
                U temp[2] = {};
                mma_f16(temp, a[0][i], b[0][j / 2] + 2 * (j % 2));
                mma_f16(temp, a[1][i], b[1][j / 2] + 2 * (j % 2));
                #pragma unroll
                for (U h = 0; h < 2; ++h) {
                    const float2 pair = __half22float2(*reinterpret_cast<half2 *>(&temp[h]));
                    acc[i][j][2 * h] += pair.x;
                    acc[i][j][2 * h + 1] += pair.y;
                }
            }
        }
    }
    float *out = part + (unsigned long long) seg * tokens * rows;
    #pragma unroll
    for (U i = 0; i < 2; ++i) {
        #pragma unroll
        for (U j = 0; j < 8; ++j) {
            const U col = bn + wn + 8 * j + 2 * (lane % 4);
            #pragma unroll
            for (U h = 0; h < 2; ++h) {
                const U row = bm + wm + 16 * i + lane / 4 + 8 * h;
                *reinterpret_cast<float2 *>(out + row * rows + col) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
            }
        }
    }
}

// y[i] = the sum over pieces of part[piece * n + i].
extern "C" __global__ void quick_gather(const float *part, float *y, U pieces, U n) {
    const U i = index1();
    if (i >= n) return;
    float sum = 0.0f;
    for (U s = 0; s < pieces; ++s) sum += part[(unsigned long long) s * n + i];
    y[i] = sum;
}

// out[s] = 1 / sqrt(mean(x[s]^2) + eps), one 128-thread block a stream.
extern "C" __global__ void quick_scale(const float *x, float *out, U d, float eps) {
    __shared__ float part[4];
    const float *row = x + blockIdx.x * d;
    float sq = 0.0f;
    for (U j = threadIdx.x; j < d; j += 128) sq += row[j] * row[j];
    sq = across(sq, part);
    if (threadIdx.x == 0) out[blockIdx.x] = 1.0f / sqrtf(sq / (float) d + eps);
}

// y = W x for few long rows, one 128-thread block a row. With `normed`, x[j] is first
// multiplied by norm[j] * scale[j / d], the loop's norm without a launch of its own.
extern "C" __global__ void quick_down(const float *w, const float *x, const float *norm, const float *scale, float *y,
                                      U k, U d, U normed) {
    __shared__ float part[4];
    const float4 *row = (const float4 *) (w + (unsigned long long) blockIdx.x * k);
    const float4 *in = (const float4 *) x, *by = (const float4 *) norm;
    float sum = 0.0f;
    for (U j = threadIdx.x; j < k / 4; j += 128) {
        const float4 a = row[j], b = in[j];
        if (normed) {
            const float4 n = by[j];
            sum += scale[j * 4 / d] * (a.x * n.x * b.x + a.y * n.y * b.y + a.z * n.z * b.z + a.w * n.w * b.w);
        } else {
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
    sum = across(sum, part);
    if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

// y = W x for many short rows, one warp a row.
extern "C" __global__ void quick_up(const float *w, const float *x, float *y, U rows, U k) {
    const U r = index1() / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    const float4 *row = (const float4 *) (w + (unsigned long long) r * k), *in = (const float4 *) x;
    float sum = 0.0f;
    for (U j = lane; j < k / 4; j += 32) {
        const float4 a = row[j], b = in[j];
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    sum = lanes(sum);
    if (lane == 0) y[r] = sum;
}
