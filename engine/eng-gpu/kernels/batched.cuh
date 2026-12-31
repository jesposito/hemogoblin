// One tile shares a row of one bank across up to eight input vectors.
// Each routed output slot is unique. No floating point atomics, and no
// dependence on the order in which slots are packed.
#include "row_tiles.cuh"

extern "C" __global__ void route_tiles(const U *ids, RowTile *tiles, U n, U banks, U bound) {
    __shared__ U counts[512], starts[512];
    U i = threadIdx.x;
    for (U e = i; e < banks; e += 128) counts[e] = 0;
    for (U j = i; j < bound; j += 128) tiles[j].count = 0;
    __syncthreads();
    for (U g = i; g < n; g += 128) if (ids[g] < banks) atomicAdd(counts + ids[g], 1u);
    __syncthreads();
    for (U e = i; e < banks; e += 128) {
        U first = 0;
        for (U j = 0; j < e; ++j) first += (counts[j] + 7) / 8;
        starts[e] = first;
    }
    __syncthreads();
    for (U g = i; g < n; g += 128) {
        U e = ids[g];
        if (e >= banks) continue;
        U r = atomicSub(counts + e, 1u) - 1;
        RowTile &tile = tiles[starts[e] + r / 8];
        tile.slot[r % 8] = g;
        if (r % 8 == 0) tile.bank = e;
        atomicAdd(&tile.count, 1u);
    }
}

// Assign one lane to the same columns as weight.cuh dot(). The hot
// formats use a constant kind so the compiler removes unused decoders.
template<int type, U width>
static __device__ __forceinline__ void batch_inner(const void *w, const float *x,
        U at, U k, U kind, const U *offset, float *sum) {
    const U lane = threadIdx.x % 32, stop = k & ~31u;
    #pragma unroll
    for (U t = 0; t < width; ++t) sum[t] = 0;
    #pragma unroll 2
    for (U j = lane; j < stop; j += 32) {
        float v = weight(w, at + j, type < 0 ? kind : U(type));
        #pragma unroll
        for (U t = 0; t < width; ++t) sum[t] = __fmaf_rn(v, x[offset[t] + j], sum[t]);
    }
    if (lane < 8) {
        for (U j = stop + lane; j < (k & ~7u); j += 8) {
            float v = weight(w, at + j, kind);
            #pragma unroll
            for (U t = 0; t < width; ++t) sum[t] = __fmaf_rn(v, x[offset[t] + j], sum[t]);
        }
    }
    #pragma unroll
    for (U t = 0; t < width; ++t) sum[t] = finish_dot(sum[t]);
    if (!lane) {
        for (U j = k & ~7u; j < k; ++j) {
            float v = weight(w, at + j, kind);
            #pragma unroll
            for (U t = 0; t < width; ++t) sum[t] += v * x[offset[t] + j];
        }
    }
}

template<U width>
static __device__ __forceinline__ void batch_product(const void *w, const float *x,
        float *y, const RowTile *tile, U first, U count, U xs, U ys, U fan,
        U row, U k, U kind, U parts, float *part) {
    U offset[width], slot[width];
    const U q = parts == 4 ? threadIdx.x / 32 : 0;
    const U piece = k / parts, at = row * k + q * piece;
    #pragma unroll
    for (U t = 0; t < width; ++t) {
        slot[t] = t < count ? (tile ? tile->slot[t] : first + t) : 0;
        offset[t] = slot[t] / fan * xs + q * piece;
    }
    float sum[width];
    #define INNER(K) batch_inner<K,width>(w, x, at, piece, kind, offset, sum)
    switch (kind) {
        case 0: INNER(0); break;
        case 8: INNER(8); break;
        case 12: INNER(12); break;
        case 21: INNER(21); break;
        case 23: INNER(23); break;
        default: INNER(-1); break;
    }
    #undef INNER
    if (parts == 4) {
        if (threadIdx.x % 32 == 0) {
            #pragma unroll
            for (U t = 0; t < width; ++t) part[8*q + t] = sum[t];
        }
        __syncthreads();
        U t = threadIdx.x;
        if (t < count) y[(tile ? tile->slot[t] : first+t) * ys + row] =
            part[t] + part[t+8] + part[t+16] + part[t+24];
    } else if (threadIdx.x % 32 == 0) {
        #pragma unroll
        for (U t = 0; t < width; ++t)
            if (t < count) y[slot[t] * ys + row] = sum[t];
    }
}

extern "C" __global__ void batched_rows(const Byte *w, const float *x, float *y,
        const RowTile *tiles, U rows, U k, U n, U kind, U xs, U ys, U fan,
        U parts, U bound, U banks, unsigned long long bank_bytes) {
    __shared__ float part[32];
    const U pos = parts == 4 ? blockIdx.x : parts == 0 ? index1() : index1() / 32;
    const U i = pos / rows, row = pos % rows;
    RowGroup group;
    if (!row_group(group, tiles, i, n, bound, banks, bank_bytes)) return;
    w += group.offset;
    // Small and partial serial tiles keep the identical column order.
    if (parts == 0) {
        float sum[8] = {};
        for (U j = 0; j < k; ++j) {
            float coeff = weight(w, row*k+j, kind);
            #pragma unroll
            for (U t = 0; t < 8; ++t) {
                if (t < group.count)
                    sum[t] = __fmaf_rn(coeff, x[(group.slot(t) / fan)*xs+j], sum[t]);
            }
        }
        for (U t = 0; t < group.count; ++t) y[group.slot(t)*ys+row] = sum[t];
        return;
    }
    #define PRODUCT(N) batch_product<N>(w, x, y, group.tile, group.first, group.count, xs, ys, fan, row, k, kind, parts, part)
    if (group.count <= 4) PRODUCT(4);
    else PRODUCT(8);
    #undef PRODUCT
}

// Serial FMA order matches prefill_impl, including its rounding at every
// column. Load four contiguous weights per worker. XOR the vector index
// into the row group so the transpose stores hit distinct shared banks.
template<int type>
__device__ __forceinline__ void serial_panel(const void *w, const float *x, float *y,
        U rows, U k, U xs, U ys, U kind, float4 a[32][32], float4 b[32][16]) {
    const U t = threadIdx.x, m = t % 16, n = t / 16;
    const U first = (blockIdx.x / (rows / 128)) * 64;
    const U row = (blockIdx.x % (rows / 128)) * 128;
    const U col = t % 8, r = t / 8, bank = r ^ (col * 4);
    float acc[8][8] = {};
    #pragma unroll 1
    for (U base = 0; base < k; base += 32) {
        const U j = base + col * 4;
        #pragma unroll
        for (U h = 0; h < 4; ++h) {
            float4 v = *reinterpret_cast<const float4 *>(x + (first + r + h*16)*xs + j);
            #pragma unroll
            for (U l = 0; l < 4; ++l)
                reinterpret_cast<float *>(b[col*4+l])[bank ^ (h*16)] = reinterpret_cast<float *>(&v)[l];
        }
        #pragma unroll 4
        for (U h = 0; h < 8; ++h) {
            const U at = (row + r + h*16)*k + j;
            #pragma unroll
            for (U l = 0; l < 4; ++l)
                reinterpret_cast<float *>(a[col*4+l])[bank ^ (h*16)] = weight(w, at+l, type < 0 ? kind : U(type));
        }
        __syncthreads();
        #pragma unroll 4
        for (U j = 0; j < 32; ++j) {
            float4 av[2] = {a[j][m ^ (j/4)], a[j][(m+16) ^ (j/4)]};
            float4 bv[2] = {b[j][n ^ (j/4)], b[j][(n+8) ^ (j/4)]};
            #pragma unroll
            for (U u = 0; u < 8; ++u) {
                #pragma unroll
                for (U v = 0; v < 8; ++v) {
                    acc[u][v] = __fmaf_rn(reinterpret_cast<float *>(bv)[u], reinterpret_cast<float *>(av)[v], acc[u][v]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (U u = 0; u < 8; ++u) {
        #pragma unroll
        for (U v = 0; v < 8; ++v)
            y[(first + n*4 + (u/4)*32 + u%4)*ys + row + m*4 + (v/4)*64 + v%4] = acc[u][v];
    }
}

extern "C" __global__ __launch_bounds__(128,4) void serial_tiles(const void *w, const float *x, float *y, U rows, U k,
        U batch, U kind, U xs, U ys) {
    __shared__ float4 a[32][32], b[32][16];
    if (blockIdx.x >= (batch/64) * (rows/128)) return;
    if (kind == 12) serial_panel<12>(w,x,y,rows,k,xs,ys,kind,a,b);
    else if (kind == 14) serial_panel<14>(w,x,y,rows,k,xs,ys,kind,a,b);
    else if (kind == 8) serial_panel<8>(w,x,y,rows,k,xs,ys,kind,a,b);
    else serial_panel<-1>(w,x,y,rows,k,xs,ys,kind,a,b);
}

// Reuse R weight rows across T tokens. The four warps still take one
// quarter each. Keep the lane FMA sequence, finish_dot and final three
// additions identical to the general .Four path.
extern "C" __global__ void quarter_rows(const float *w, const float *x, float *y,
        U rows, U k, U tokens) {
    constexpr U R = 4, T = 8;
    if (blockDim.x != 128 || !rows || rows % R || tokens % T || k % 128) return;
    const U tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const U row = blockIdx.x % (rows/R) * R, first = blockIdx.x / (rows/R) * T;
    if (first >= tokens) return;
    const U part = k / 4;
    float sum[R][T] = {};
    #pragma unroll 2
    for (U j = lane; j < part; j += 32) {
        float a[R], b[T];
        #pragma unroll
        for (U r = 0; r < R; ++r) a[r] = w[(row+r)*k + part*warp + j];
        #pragma unroll
        for (U t = 0; t < T; ++t) b[t] = x[(first+t)*k + part*warp + j];
        #pragma unroll
        for (U r = 0; r < R; ++r) {
            #pragma unroll
            for (U t = 0; t < T; ++t) sum[r][t] = __fmaf_rn(a[r], b[t], sum[r][t]);
        }
    }
    __shared__ float subtotal[4][R*T];
    #pragma unroll
    for (U r = 0; r < R; ++r) {
        #pragma unroll
        for (U t = 0; t < T; ++t) {
            const float v = finish_dot(sum[r][t]);
            if (!lane) subtotal[warp][t*R+r] = v;
        }
    }
    __syncthreads();
    if (tid < R*T) {
        y[(first + tid/R)*rows + row + tid%R] =
            subtotal[0][tid] + subtotal[1][tid] + subtotal[2][tid] + subtotal[3][tid];
    }
}
