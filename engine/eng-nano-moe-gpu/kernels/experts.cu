// Expert products for long calls. An expert's weights are unpacked once for up to 64 words and
// multiplied as 8-bit integers. The input scaling and the integer tile layout follow
// ggml/src/ggml-cuda/{quantize.cu,mmq.cuh,mma.cuh} of llama.cpp at 050ee92d04c2, MIT: see eng-gpu/NOTICE.
// A product's floats depend on its expert and its word alone, not on the tile's size or place.
// Blocks have 256 threads. Refresh the embedded PTX with `make experts`.
//
// Packed inputs lie as the lanes of a warp read them: for eight places and 32 values, 256 bytes of
// codes, lane 4 * place + h holding values 4h .. 4h + 3 and 16 + 4h .. 19 + 4h, and eight scales.
// A tile starts at a place that is a multiple of 8; places no route uses have the route ~0.
#include "weight.cuh"
#include "codebooks.cuh"

struct Tile { U slot, first, count; };

// Packs every place's input row of `k`: 32 values share a scale. Place p reads row routes[p] / used of x.
extern "C" __global__ void experts_pack(const float *x, const U *routes, U *codes, float *scales, U k, U places, U used) {
    const U i = blockIdx.x * 128 + threadIdx.x, p = i / (k / 4), at = i % (k / 4), e = at % 8;
    if (p >= places || routes[p] == ~0u) return;
    const float4 f = reinterpret_cast<const float4 *>(x + (unsigned long long)(routes[p] / used) * k)[at];
    float peak = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
    #pragma unroll
    for (U o = 4; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o, 8));
    const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
    const unsigned long long line = (unsigned long long)(p / 8) * (k / 32) + at / 8;
    codes[line * 64 + 8 * (p % 8) + 2 * (e % 4) + e / 4] = (U(int(roundf(f.x * inv))) & 255) | (U(int(roundf(f.y * inv))) & 255) << 8
        | (U(int(roundf(f.z * inv))) & 255) << 16 | U(int(roundf(f.w * inv))) << 24;
    if (e == 0) scales[line * 8 + p % 8] = peak > 0.0f ? 1.0f / inv : 0.0f;
}

// Four magnitudes, none of them 0, negated where the low four bits of `signs` say so.
static __device__ __forceinline__ U negate(U mags, U signs) {
    const U ones = ((signs & 15) * 0x00204081u) & 0x01010101u;
    return (mags ^ (ones * 255u)) + ones;
}

static __device__ __forceinline__ U even(U signs) { return signs | (__popc(signs) & 1) << 7; }

// Four magnitudes from two bits each: 8, 25 or 43.
static __device__ __forceinline__ U two_bits(U v) {
    v = (v & 15) | (v & 0xf0) << 12;
    v = (v | v << 6) & 0x03030303u;
    return 0x08080808u + v * 17 + ((v >> 1) & 0x01010101u);
}

// Four numbers of three bits, a byte each.
static __device__ __forceinline__ U three_bits(U v) {
    v = (v & 0x3f) | (v & 0xfc0) << 10;
    return (v | v << 5) & 0x07070707u;
}

// N words from an even address. Nothing behind them is read.
template<U N>
static __device__ __forceinline__ void words(const Byte *p, U *to) {
    const U shift = U(reinterpret_cast<unsigned long long>(p) & 2) * 8;
    const U *from = reinterpret_cast<const U *>(p - shift / 8);
    U low = from[0];
    #pragma unroll
    for (U i = 0; i < N; ++i) {
        const U high = i + 1 < N || shift ? (i + 1 < N ? from[i + 1] : U(*reinterpret_cast<const unsigned short *>(from + N))) : 0;
        to[i] = __funnelshift_rc(low, high, shift);
        low = high;
    }
}

static __device__ __forceinline__ U half_word(const Byte *p) { return *reinterpret_cast<const unsigned short *>(p); }

// A quarter of a 256-weight block: 16 words of weights in q and the scale of each 16 in d.
template<U K>
static __device__ __forceinline__ void unpack(const Byte *p, U mine, U *q, float *d) {
    U code[4], sign[2] = {0, 0};
    const float scale = fp16(p) * (K == 21 ? 1.0f : K == 18 ? 0.25f : 0.125f);
    U high = 0, levels = 0;
    if (K == 22) words<2>(p + 2 + 8 * mine, code); else words<4>(p + 2 + 16 * mine, code);
    if (K == 18) words<2>(p + 66 + 8 * mine, sign);
    if (K == 21) words<2>(p + 74 + 8 * mine, sign);
    if (K == 22) words<2>(p + 34 + 8 * mine, sign);
    if (K == 21 || K == 22) high = half_word(p + 66 + 2 * mine);
    if (K == 21) levels = p[106 + mine];
    if (K == 17) levels = half_word(p + 66 + 2 * mine);
    if (K == 22) levels = half_word(p + 74 + 2 * mine);
    #pragma unroll
    for (U i = 0; i < 4; ++i) {
        // Sixteen weights.
        const U unit = i / 2, half = i % 2;
        if (K == 18 || K == 16) {
            const U word = K == 18 ? sign[unit] : code[2 * unit + 1];
            #pragma unroll
            for (U g = 0; g < 2; ++g) {
                const U signs = even((word >> (7 * (2 * half + g))) & 127);
                U lo, hi;
                if (K == 18) {
                    lo = three_bits(IQ3XXS_16[(code[i] >> (16 * g)) & 255]);
                    hi = three_bits(IQ3XXS_16[(code[i] >> (16 * g + 8)) & 255]);
                    lo = 0x04040404u + lo * 8 + ((lo & lo >> 1 & lo >> 2 & 0x01010101u) << 1);
                    hi = 0x04040404u + hi * 8 + ((hi & hi >> 1 & hi >> 2 & 0x01010101u) << 1);
                } else {
                    const U grid = IQ2XXS_16[(code[2 * unit] >> (8 * (2 * half + g))) & 255];
                    lo = two_bits(grid);
                    hi = two_bits(grid >> 8);
                }
                q[4 * i + 2 * g] = negate(lo, signs);
                q[4 * i + 2 * g + 1] = negate(hi, signs >> 4);
            }
            d[i] = scale * float(2 * (word >> 28) + 1);
        } else if (K == 21) {
            #pragma unroll
            for (U g = 0; g < 4; ++g) {
                const U index = ((code[i] >> (8 * g)) & 255) | ((high >> (4 * i + g)) & 1) << 8;
                q[4 * i + g] = negate(0x01010101u + 2 * three_bits(IQ3S_16[index]), sign[unit] >> (16 * half + 4 * g));
            }
            d[i] = scale * float(2 * ((levels >> (4 * unit)) & 15) + 1);
        } else {
            #pragma unroll
            for (U g = 0; g < 2; ++g) {
                U grid, signs;
                if (K == 17) {
                    const U v = code[i] >> (16 * g);
                    grid = IQ2XS_16[v & 511];
                    signs = even((v >> 9) & 127);
                } else {
                    const U j = 2 * i + g;
                    grid = IQ2S_16[((code[j / 4] >> (8 * (j % 4))) & 255) | ((high >> (2 * j)) & 3) << 8];
                    signs = (sign[j / 4] >> (8 * (j % 4))) & 255;
                }
                q[4 * i + 2 * g] = negate(two_bits(grid), signs);
                q[4 * i + 2 * g + 1] = negate(two_bits(grid >> 8), signs >> 4);
            }
            d[i] = scale * float(2 * ((levels >> (4 * i)) & 15) + 1);
        }
    }
}

static __device__ __forceinline__ int4 mma32(const U *a, const U *b, const U *x) {
    int4 r;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a[0]), "r"(b[0]), "r"(a[1]), "r"(b[1]), "r"(x[0]), "r"(x[1]));
    return r;
}

static __device__ __forceinline__ int4 mma16(U a, U b, U x) {
    int4 r;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a), "r"(b), "r"(x));
    return r;
}

// max(16 * tanh(x / 16), 0) squared, as in nanomoe.cu.
static __device__ __forceinline__ float act(float v) {
    const float c = fmaxf(16.0f * tanhf(v / 16.0f), 0.0f);
    return c * c;
}

// 64 rows of one tile. Each of the 64 groups of four threads unpacks 256 weights of a row, then a warp
// multiplies 32 rows by 16 words, 32 weights at a time. IQ2_XS and IQ2_S scale 16 weights at a time.
// UP squares the products and writes them packed, as experts_pack would; otherwise they are written
// as floats, a row of `rows` for each place.
template<U K, bool UP>
static __device__ __forceinline__ void tile(const Byte *bank, const uint2 *codes, const float2 *scales, Byte *packed, float *out, U k, U rows, U r0, Tile a) {
    constexpr U bytes = K == 16 ? 66 : K == 17 ? 74 : K == 18 ? 98 : K == 21 ? 110 : 82;
    constexpr bool halves = K == 17 || K == 22;
    // 68 words a row, so that eight rows times four words are 32 different banks.
    __shared__ __align__(16) U w[64][68];
    __shared__ float s[halves ? 2 : 1][8][64];
    const U t = threadIdx.x, lane = t % 32, u = lane / 4, h = lane % 4, warp = t / 32;
    const U r = 32 * (warp / 4), c0 = 16 * (warp % 4), row = t / 4, mine = t % 4, group = a.first / 8 + c0 / 8, lines = k / 32;
    float acc[2][2][4];
    #pragma unroll
    for (U i = 0; i < 16; ++i) acc[i / 8][i / 4 % 2][i % 4] = 0.0f;
    #pragma unroll 1
    for (U b = 0; b < k / 256; ++b) {
        __syncthreads();
        const Byte *p = bank + bytes * ((unsigned long long)(r0 + row) * (k / 256) + b);
        U q[16];
        float d[4];
        unpack<K>(p, mine, q, d);
        #pragma unroll
        for (U i = 0; i < 4; ++i) {
            *reinterpret_cast<uint4 *>(w[row] + 16 * mine + 4 * i) = make_uint4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]);
            if (halves || i % 2 == 0) s[halves ? i % 2 : 0][2 * mine + i / 2][row] = d[i];
        }
        __syncthreads();
        if (c0 >= a.count) continue;
        #pragma unroll 1
        for (U z = 0; z < 8; ++z) {
            #pragma unroll
            for (U j = 0; j < 2; ++j) {
                if (c0 + 8 * j >= a.count) break;
                const unsigned long long line = (unsigned long long)(group + j) * lines + 8 * b + z;
                const uint2 v = codes[line * 32 + lane];
                const float2 d = scales[line * 4 + h];
                const U x[2] = {v.x, v.y};
                #pragma unroll
                for (U m = 0; m < 2; ++m) {
                    const U top = r + 16 * m + u;
                    const U lo[2] = {w[top][8 * z + h], w[top][8 * z + h + 4]}, hi[2] = {w[top + 8][8 * z + h], w[top + 8][8 * z + h + 4]};
                    const float l0 = s[0][z][top], h0 = s[0][z][top + 8];
                    float *sum = acc[m][j];
                    if (halves) {
                        const float l1 = s[halves ? 1 : 0][z][top], h1 = s[halves ? 1 : 0][z][top + 8];
                        const int4 e = mma16(lo[0], hi[0], x[0]), f = mma16(lo[1], hi[1], x[1]);
                        sum[0] = __fmaf_rn(d.x, __fmaf_rn(l0, float(e.x), l1 * float(f.x)), sum[0]);
                        sum[1] = __fmaf_rn(d.y, __fmaf_rn(l0, float(e.y), l1 * float(f.y)), sum[1]);
                        sum[2] = __fmaf_rn(d.x, __fmaf_rn(h0, float(e.z), h1 * float(f.z)), sum[2]);
                        sum[3] = __fmaf_rn(d.y, __fmaf_rn(h0, float(e.w), h1 * float(f.w)), sum[3]);
                    } else {
                        const int4 e = mma32(lo, hi, x);
                        sum[0] = __fmaf_rn(l0 * d.x, float(e.x), sum[0]);
                        sum[1] = __fmaf_rn(l0 * d.y, float(e.y), sum[1]);
                        sum[2] = __fmaf_rn(h0 * d.x, float(e.z), sum[2]);
                        sum[3] = __fmaf_rn(h0 * d.y, float(e.w), sum[3]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (U i = 0; i < 4; ++i) {
        const U j = i / 2, f = i % 2, c = c0 + 8 * j + 2 * h + f;
        if (UP) {
            // The warp holds the 32 rows that share a scale; lanes of one h hold one word.
            float v[4], peak = 0.0f;
            #pragma unroll
            for (U n = 0; n < 4; ++n) {
                v[n] = act(acc[n / 2][j][2 * (n % 2) + f]);
                peak = fmaxf(peak, v[n]);
            }
            #pragma unroll
            for (U o = 16; o >= 4; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
            const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
            if (c >= a.count) continue;
            const unsigned long long line = (unsigned long long)(group + j) * (rows / 32) + (r0 + r) / 32;
            #pragma unroll
            for (U n = 0; n < 4; ++n)
                packed[line * 256 + 32 * (c % 8) + 8 * (2 * (n % 2) + u / 4) + 4 * (n / 2) + u % 4] = Byte(int(roundf(v[n] * inv)));
            if (u == 0) out[line * 8 + c % 8] = peak > 0.0f ? 1.0f / inv : 0.0f;
        } else if (c < a.count) {
            #pragma unroll
            for (U n = 0; n < 4; ++n)
                out[(unsigned long long)(a.first + c) * rows + r0 + r + 8 * n + u] = acc[n / 2][j][2 * (n % 2) + f];
        }
    }
}

// Every tile's places times its expert's `rows` rows of `k` weights, 64 rows a block: `k` a multiple
// of 256, `rows` of 64. experts_up_* write codes to `packed` and scales to `out`, experts_down_* floats to `out`.
#define EXPERTS(NAME, K, UP) extern "C" __global__ void __launch_bounds__(256, 3) NAME##_##K(const Byte *w, const U *codes, const float *scales, \
        const Tile *tiles, Byte *packed, float *out, U k, U rows, U n, unsigned long long stride) { \
    const U blocks = rows / 64, i = blockIdx.x / blocks; \
    if (i >= n) return; \
    const Tile a = tiles[i]; \
    tile<K, UP>(w + a.slot * stride, reinterpret_cast<const uint2 *>(codes), reinterpret_cast<const float2 *>(scales), packed, out, k, rows, blockIdx.x % blocks * 64, a); \
}
#define BOTH(K) EXPERTS(experts_up, K, true) EXPERTS(experts_down, K, false)
BOTH(16)
BOTH(17)
BOTH(18)
BOTH(21)
BOTH(22)

// sum[t][l] = a token's weights times its experts' rows in `parts`, added in the order of their
// choice as in nmoe_mix. places[route] is the row of a route. A thread a latent channel.
extern "C" __global__ void experts_sum(const float *parts, const U *places, const float *weights, float *sum, U latent, U used, U tokens) {
    const U i = blockIdx.x * blockDim.x + threadIdx.x, t = i / latent, l = i % latent;
    if (t >= tokens) return;
    float acc = 0.0f;
    for (U e = t * used; e < (t + 1) * used; ++e) acc += weights[e] * parts[(unsigned long long) places[e] * latent + l];
    sum[i] = acc;
}
