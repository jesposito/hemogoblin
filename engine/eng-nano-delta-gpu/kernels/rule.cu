// The matrix of many words in two passes. Adapted from chonk.cpp 7310c97, chonk-gdp gdp3_v3.
// MIT, Copyright (c) 2026 V3sr, see LICENSE-chonk. Changed: the triangular system is solved a
// column a thread, without an inverse, and the number of corrections a word is free.
// The tiles in pairs.cuh come from llama.cpp, MIT, see LICENSE-ggml.
#include "pairs.cuh"

constexpr int N = 16, D = 128, V = 64;

// What N words do to a head's matrix S, without knowing S:
// [corrections; outputs] = bias + (hi + lo) S. Operands lie in the lane order of the products.
template<int R> struct alignas(16) Rule {
    uint4 hi[R+1][D/16][32], lo[R+1][D/16][32];
    float bias[(R+1)*N][V];
    float decay[N+1];       // after the last word: of the whole chunk, then since each word
};

template<int A, int B> __device__ float value(const Tile<A,B> &a, int r, int c) {
    const int i = Tile<A,B>::at(r,c);
    return __bfloat162float(a.hi[i]) + __bfloat162float(a.lo[i]);
}

#define RULE_ARGS const float *q, const float *k, const float *v, const float *z, const float *alpha, const float *beta, \
    U sq, U sk, U sv, U sz, U sa, U sb, const float *params, float *state, float *out, float eps, U flags, U batch, U heads
#define RULE_CALL q, k, v, z, alpha, beta, sq, sk, sv, sz, sa, sb, params, state, out, eps, flags, batch, heads

// One block a head and chunk, all at once.
template<int R> __device__ __forceinline__ void prepare(RULE_ARGS, void *room, U first) {
    constexpr int C = R*N;
    __shared__ struct {
        Tile<C,D> k;
        Tile<N,D> q;
        float lower[C][C], p[N][C], decay[N][N+1], keep[N], beta[C];
    } s;
    const int i = threadIdx.x, warp = i/32, lane = i%32;
    const U h = blockIdx.x%heads, chunk = blockIdx.x/heads, t0 = (first+chunk)*N;
    const int n = batch > t0 ? min(U(N), batch-t0) : 0;
    Rule<R> &rule = static_cast<Rule<R> *>(room)[blockIdx.x];
    const float *a = params + 4*heads*((R+1)*D+R*V), *dt = a+heads;
    #pragma unroll 4
    for (int e = i; e < (C+N)*D/2; e += 256) {
        const int r = e/(D/2), c = e%(D/2)*2;
        const int t = r < C ? r/R : r-C;
        const float *row = r < C ? k+(t0+t)*sk+(r%R*heads+h)*D+c : q+(t0+t)*sq+h*D+c;
        const float2 x = t < n ? make_float2(row[0], row[1]) : make_float2(0.f, 0.f);
        if (r < C) s.k.put(r, c, x.x, x.y); else s.q.put(r-C, c, x.x, x.y);
    }
    if (i < C) s.beta[i] = i/R < n ? sigmoid(beta[(t0+i/R)*sb+i%R*heads+h]) : 0.f;
    if (i < N) {
        float g = 0.f;
        if (i < n) {
            g = alpha[(t0+i)*sa+h]+dt[h];
            g = a[h]*(g > 20.f ? g : g < -20.f ? expf(g) : log1pf(expf(g)));
        }
        s.keep[i] = expf(g);
    }
    __syncthreads();

    // decay[t][u]: the product over words u to t, one if there are none.
    #pragma unroll 1
    for (int e = i; e < N*(N+1); e += 256) {
        const int t = e/(N+1);
        float f = 1.f;
        for (int u = e%(N+1); u <= t; ++u) f *= s.keep[u];
        s.decay[t][e%(N+1)] = f;
    }
    // The blocks on and below the diagonal of K K', then Q K', eight columns a warp.
    constexpr int pieces = R*(R+1) + 2*R, most = (pieces+7)/8;
    Acc gram[most];
    int top[most], left_[most];
    #pragma unroll
    for (int e = 0; e < most; ++e) {
        int at = (warp+8*e)/2, b = 0;
        while (b < R && at > b) at -= ++b;
        top[e] = b; left_[e] = at*16 + (warp+8*e)%2*8;
        gram[e] = {};
        if (warp+8*e >= pieces) { top[e] = -1; continue; }
        if (b < R) product<D,false,false>(gram[e], s.k, s.k, b*16, left_[e]);
        else product<D,false,false>(gram[e], s.q, s.k, 0, left_[e]);
    }
    __syncthreads();
    #pragma unroll
    for (int e = 0; e < most; ++e) {
        if (top[e] < 0) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = lane/4 + j/2*8, c = left_[e] + lane%4*2 + j%2;
            if (top[e] < R) {
                const int row = top[e]*16 + r;
                s.lower[row][c] = c < row ? gram[e].f[j]*s.beta[row]*s.decay[row/R][c/R+1] : 0.f;
            } else s.p[r][c] = c/R <= r ? gram[e].f[j]*s.decay[r][c/R+1] : 0.f;
        }
    }
    __syncthreads();
    if (i < N+1 && n) rule.decay[i] = s.decay[n-1][i];
    if (i >= D+V) return;

    // One column a thread: first those of S, then the constant ones.
    float x[C];
    #pragma unroll
    for (int r = 0; r < C; ++r)
        x[r] = s.beta[r]*(i < D ? -s.decay[r/R][0]*value(s.k, r, i) : r/R < n ? v[(t0+r/R)*sv+(r%R*heads+h)*V+i-D] : 0.f);
    #pragma unroll
    for (int c = 0; c < C-1; ++c) {
        #pragma unroll
        for (int r = c+1; r < C; ++r) x[r] = __fmaf_rn(-s.lower[r][c], x[c], x[r]);
    }
    auto put = [&](int r, float y) {
        if (i >= D) { rule.bias[r][i-D] = y; return; }
        const int at = (r%8*4 + i%8/2)*8 + (r%16/8 + i%16/8*2)*2 + i%2;
        const nv_bfloat16 h = __float2bfloat16_rn(y);
        reinterpret_cast<nv_bfloat16 *>(rule.hi[r/16][i/16])[at] = h;
        reinterpret_cast<nv_bfloat16 *>(rule.lo[r/16][i/16])[at] = __float2bfloat16_rn(y-__bfloat162float(h));
    };
    #pragma unroll
    for (int r = 0; r < C; ++r) put(r, x[r]);
    #pragma unroll
    for (int t = 0; t < N; ++t) {
        float y = i < D ? s.decay[t][0]*value(s.q, t, i) : 0.f;
        #pragma unroll
        for (int c = 0; c < (t+1)*R; ++c) y = __fmaf_rn(s.p[t][c], x[c], y);
        put(C+t, y);
    }
}

// Eight rows of one head's matrix a block, in registers, through `chunks` rules.
template<int R> __device__ __forceinline__ void carry(RULE_ARGS, const void *room, U first, U chunks) {
    constexpr int C = R*N;
    __shared__ struct { Tile<C,D> k; Tile<D,8> state; Tile<C,8> delta; } s;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32, r = lane/4, c = lane%4*2, row = warp*16;
    const U h = blockIdx.x/(V/8), v0 = blockIdx.x%(V/8)*8;
    float *matrix = state + 3*heads*((R+1)*D+R*V) + (h*V+v0)*D;
    const bool reset = (flags & 1) && !first;
    Acc mem[2];
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) mem[b].f[j] = reset ? 0.f : matrix[(c+j%2)*D + row+64*b+r+j/2*8];
    }
    for (U chunk = 0; chunk < chunks; ++chunk) {
        const Rule<R> &rule = static_cast<const Rule<R> *>(room)[chunk*heads+h];
        const U t0 = (first+chunk)*N;
        const int n = min(U(N), batch-t0);
        // Nobody reads the tile of the state after the second barrier of a round.
        mem[0].store(s.state, row+r, c);
        mem[1].store(s.state, row+64+r, c);
        __syncthreads();
        // Each warp takes 16 rows of the rule; more than three corrections take further turns.
        #pragma unroll
        for (int part = warp; part < R+1; part += 4) {
            Acc y = {};
            #pragma unroll
            for (int j = 0; j < D/16; ++j) {
                const uint4 ah = rule.hi[part][j][lane], al = rule.lo[part][j][lane];
                const uint2 bh = right<true>(s.state, 0, j*16, false), bl = right<true>(s.state, 0, j*16, true);
                y.add(al, bl); y.add(al, bh); y.add(ah, bl); y.add(ah, bh);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int at = part*16 + r + j/2*8, col = v0+c+j%2;
                y.f[j] += rule.bias[at][col];
                if (part < R) y.f[j] *= rule.decay[at/R+1];
                else if (at-C < n) out[((t0+at-C)*heads+h)*V+col] = y.f[j]*silu(z[(t0+at-C)*sz+h*V+col]);
            }
            if (part < R) y.store(s.delta, part*16+r, c);
        }
        #pragma unroll 4
        for (int e = threadIdx.x; e < C*D/2; e += 128) {
            const int at = e/(D/2), d = e%(D/2)*2;
            const float *x = k+(t0+at/R)*sk+(at%R*heads+h)*D+d;
            const float2 pair = at/R < n ? make_float2(x[0], x[1]) : make_float2(0.f, 0.f);
            s.k.put(at, d, pair.x, pair.y);
        }
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) mem[b].f[j] *= rule.decay[0];
            product<C,true,true,true>(mem[b], s.k, s.delta, row+64*b, 0);
        }
    }
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) matrix[(c+j%2)*D + row+64*b+r+j/2*8] = mem[b].f[j];
    }
}

extern "C" __global__ __launch_bounds__(256,2) void rule_prepare(RULE_ARGS, void *room, U first) {
    if (blockDim.x == 256) prepare<3>(RULE_CALL, room, first);
}
extern "C" __global__ __launch_bounds__(128,2) void rule_carry(RULE_ARGS, const void *room, U first, U chunks) {
    if (blockDim.x == 128) carry<3>(RULE_CALL, room, first, chunks);
}
