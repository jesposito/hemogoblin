// Offline input for the embedded sm_50 module. --fmad=false keeps the GGML
// scale and minimum operations separate. Only dot products use explicit FMA.
#include "weight.cuh"
#include "multi.cuh"
#include "split.cuh"
#include "variant.cuh"
#include "plain.cuh"
#include "shared.cuh"

// Y[batch,rows] = X[batch,k] * transpose(W[rows,k]).
__device__ __forceinline__ void run_project(const void *w, const float *x, float *y,
                                    U rows, U k, U batch, U kind) {
    U i = index1() / 32;
    if (i >= rows * batch) return;
    float s = vector_dot(w, (i % rows) * k, x + (i / rows) * k, k, kind);
    if (threadIdx.x % 32 == 0) y[i] = s;
}

extern "C" __global__ void project(const void *w, const float *x, float *y,
                                    U rows, U k, U batch, U kind) {
    U i = index1() / 32;
    if (i >= rows * batch) return;
    float a = dot(w, (i % rows) * k, x + (i / rows) * k, k, kind);
    if (threadIdx.x % 32 == 0) y[i] = a;
}

extern "C" __global__ void vector_rows(const void *w, const float *x, float *y, U rows, U k, U batch, U kind) {
    run_project(w, x, y, rows, k, batch, kind);
}

// For complete 8 x 4 prompt tiles, reuse each activation across four
// weight rows and each decoded weight across eight tokens. Each lane
// retains its own ordered partial sums throughout the inner loop.
template<U kind>
__device__ inline void tile(const void *w, const float *x, float *y,
                            U k, U rows, U row, U lane) {
    float sums[4][8] = {};
    #pragma unroll 1
    for (U j = lane; j < k; j += 32) {
        float a[8];
        #pragma unroll
        for (U t = 0; t < 8; ++t) a[t] = x[t * k + j];
        #pragma unroll
        for (U r = 0; r < 4; ++r) {
            float v = weight(w, (row + r) * k + j, kind);
            #pragma unroll
            for (U t = 0; t < 8; ++t)
                sums[r][t] = __fmaf_rn(v, a[t], sums[r][t]);
        }
    }
    #pragma unroll
    for (U r = 0; r < 4; ++r) {
        #pragma unroll
        for (U t = 0; t < 8; ++t) {
            float sum = finish_dot(sums[r][t]);
            if (lane == 0) y[t * rows + row + r] = sum;
        }
    }
}

extern "C" __global__ void project_tile(const void *w, const float *x, float *y,
                                         U rows, U k, U batch, U kind) {
    U i = index1() / 32, lane = threadIdx.x % 32;
    U first = (i / (rows / 4)) * 8, row = (i % (rows / 4)) * 4;
    if (first >= batch) return;
    x += first * k;
    y += first * rows;
    if (kind == 12) tile<12>(w, x, y, k, rows, row, lane);
    else tile<14>(w, x, y, k, rows, row, lane);
}

// For full-width rows in a prompt, decode each weight once per eight tokens.
extern "C" __global__ void project8(const void *w, const float *x, float *y,
                                     U rows, U k, U batch, U kind) {
    U i = index1() / 32, lane = threadIdx.x % 32;
    U first = (i / rows) * 8, row = i % rows;
    if (first >= batch) return;
    float sums[8] = {};
    #pragma unroll 1
    for (U j = lane; j < k; j += 32) {
        float v = weight(w, row * k + j, kind);
        #pragma unroll
        for (U t = 0; t < 8; ++t)
            if (first + t < batch)
                sums[t] = __fmaf_rn(v, x[(first + t) * k + j], sums[t]);
    }
    #pragma unroll
    for (U t = 0; t < 8; ++t) {
        float sum = finish_dot(sums[t]);
        if (lane == 0 && first + t < batch) y[(first + t) * rows + row] = sum;
    }
}

__device__ __forceinline__ void run_embedding(const void *w, float *x, const U *ids, U token,
                                      U n, U batch, U kind) {
    U i = index1();
    if (i >= n * batch) return;
    U id = batch == 1 && token != mask ? token : ids[i / n];
    x[i] = weight(w, id * n + i % n, kind);
}

extern "C" __global__ void embedding(const void *w, float *x, const U *ids, U token,
                                      U n, U batch, U kind) {
    run_embedding(w, x, ids, token, n, batch, kind);
}

// One 128-thread block per token. Sum rounded squares in double.
__device__ __forceinline__ void run_rms(const float *x, const void *w, float *out, U n, float eps, U kind) {
    __shared__ double sums[128];
    x += blockIdx.x * n;
    out += blockIdx.x * n;
    U lane = threadIdx.x;
    double value = 0;
    for (U i = lane; i < n; i += 128) value += double(x[i] * x[i]);
    sums[lane] = value;
    __syncthreads();
    for (U stride = 64; stride; stride /= 2) {
        if (lane < stride) sums[lane] += sums[lane + stride];
        __syncthreads();
    }
    float scale = 1.0f / sqrtf(float(sums[0] / n) + eps);
    for (U i = lane; i < n; i += 128) out[i] = x[i] * scale * weight(w, i, kind == 30 ? 30 : kind == 1);
}

extern "C" __global__ void rms(const float *x, const void *w, float *out, U n, float eps, U kind) {
    run_rms(x, w, out, n, eps, kind);
}

// Fast mode. Reduction order follows ggml-cuda/{norm.cu,common.cuh}
// at 050ee92d04c2 (MIT, see LICENSE-ggml). One block owns a whole row.
__device__ __forceinline__ float rms_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

template<U Threads>
__device__ __forceinline__ void fast_norm(const float *x, const void *w, float *out, U n, float eps, U kind) {
    if (blockDim.x != Threads) return;
    __shared__ float sums[Threads / 32];
    x += blockIdx.x * n;
    out += blockIdx.x * n;
    const U t = threadIdx.x, lane = t & 31;
    float v = 0;
    for (U i = t; i < n; i += Threads) v = __fmaf_rn(x[i], x[i], v);
    v = rms_sum(v);
    if (!lane) sums[t / 32] = v;
    __syncthreads();
    const float total = rms_sum(lane < Threads / 32 ? sums[lane] : 0.0f);
    const float scale = rsqrtf(total / float(n) + eps);
    for (U i = t; i < n; i += Threads) out[i] = x[i] * scale * weight(w, i, kind == 30 ? 30 : kind == 1);
}

extern "C" __global__ void rms_fast512(const float *x, const void *w, float *out, U n, float eps, U kind) {
    fast_norm<512>(x, w, out, n, eps, kind);
}

extern "C" __global__ void rms_fast1024(const float *x, const void *w, float *out, U n, float eps, U kind) {
    fast_norm<1024>(x, w, out, n, eps, kind);
}

__device__ __forceinline__ void run_rotate(float *q, float *key, const float *table,
                                    U head, U e, U kv, U batch) {
    U i = 2 * index1();
    bool second = i >= e * batch;
    U n = second ? kv : e;
    float *x = second ? key : q;
    if (second) i -= e * batch;
    if (i >= n * batch) return;
    U at = (i / n) * head + i % head;
    float c = table[at], s = table[at + 1];
    float a = x[i], b = x[i + 1];
    x[i] = a * c - b * s;
    x[i + 1] = a * s + b * c;
}

extern "C" __global__ void rotate(float *q, float *key, const float *table,
                                    U head, U e, U kv, U batch) {
    run_rotate(q, key, table, head, e, kv, batch);
}

// Row (query,head) has stride 'seen', including the previous cache prefix.
// No kernel reads the unreadable suffix beyond prefix + query.
__device__ __forceinline__ void run_scores(const float *q, const float *keys, float *p, U heads,
                                   U head, U kv_heads, U seen, U batch, float scale) {
    U i = index1() / 32;
    if (i >= heads * seen * batch) return;
    U row = i / seen, t = i % seen, h = row % heads;
    if (t > seen - batch + row / heads) return;
    U offset = (t * kv_heads + h / (heads / kv_heads)) * head;
    float s = dot(keys, offset, q + row * head, head, 0);
    if (threadIdx.x % 32 == 0) p[i] = s * scale;
}

extern "C" __global__ void scores(const float *q, const float *keys, float *p, U heads,
                                   U head, U kv_heads, U seen, U batch, float scale) {
    run_scores(q, keys, p, heads, head, kv_heads, seen, batch, scale);
}

__device__ __forceinline__ void run_softmax(float *p, U heads, U seen, U batch) {
    U h = index1();
    if (h >= heads * batch) return;
    U tokens = seen - batch + h / heads + 1;
    float *row = p + h * seen;
    float largest = row[0];
    for (U t = 1; t < tokens; ++t) largest = fmaxf(largest, row[t]);
    double sum = 0;
    for (U t = 0; t < tokens; ++t) {
        row[t] = expf(row[t] - largest);
        sum += row[t];
    }
    float inv = float(1.0 / sum);
    for (U t = 0; t < tokens; ++t) row[t] *= inv;
}

extern "C" __global__ void softmax(float *p, U heads, U seen, U batch) {
    run_softmax(p, heads, seen, batch);
}

__device__ __forceinline__ void run_attend(const float *p, const float *values, float *out,
                                   U heads, U head, U kv_heads, U seen, U batch) {
    U i = index1();
    if (i >= heads * head * batch) return;
    U row = i / head, h = row % heads;
    U tokens = seen - batch + row / heads + 1;
    U offset = h / (heads / kv_heads) * head + i % head;
    float sum = 0;
    for (U t = 0; t < tokens; ++t)
        sum += p[row * seen + t] * values[t * kv_heads * head + offset];
    out[i] = sum;
}

extern "C" __global__ void attend(const float *p, const float *values, float *out,
                                   U heads, U head, U kv_heads, U seen, U batch) {
    run_attend(p, values, out, heads, head, kv_heads, seen, batch);
}

// 0 adds a residual, 1 multiplies, 2 fuses SiLU and multiplication.
__device__ __forceinline__ void run_combine(float *x, const float *y, U n, U op) {
    U i = index1();
    if (i >= n) return;
    float a = x[i];
    if (op == 2) a = a / (1.0f + expf(-a));
    x[i] = op == 0 ? a + y[i] : a * y[i];
}

extern "C" __global__ void combine(float *x, const float *y, U n, U op) {
    run_combine(x, y, n, op);
}

// Decode only. Each warp selects a projection, including its own GGML type.
// Q, K and V may have different row counts or block layouts.
__device__ __forceinline__ void run_qkv(const void *wq, const void *wk, const void *wv,
                               const float *x, float *q, float *key, float *value,
                               U e, U kv, U tq, U tk, U tv) {
    U i = index1() / 32;
    if (i >= e + 2 * kv) return;
    bool first = i < e, second = i < e + kv;
    U row = first ? i : second ? i - e : i - e - kv;
    auto *w = first ? wq : second ? wk : wv;
    auto *out = first ? q : second ? key : value;
    float s = vector_dot(w, row * e, x, e, first ? tq : second ? tk : tv);
    if (threadIdx.x % 32 == 0) out[row] = s;
}

extern "C" __global__ void qkv(const void *wq, const void *wk, const void *wv,
                               const float *x, float *q, float *key, float *value,
                               U e, U kv, U tq, U tk, U tv) {
    run_qkv(wq, wk, wv, x, q, key, value, e, kv, tq, tk, tv);
}

// The gate and up products have equal dimensions and independent weights.
__device__ __forceinline__ void run_gate_up(const void *gate, const void *up, const float *x,
                                   float *g, float *u, U rows, U k, U tg, U tu) {
    U i = index1() / 32;
    if (i >= 2 * rows) return;
    bool first = i < rows;
    U row = first ? i : i - rows;
    float s = vector_dot(first ? gate : up, row * k, x, k, first ? tg : tu);
    if (threadIdx.x % 32 == 0) (first ? g : u)[row] = s;
}

extern "C" __global__ void gate_up(const void *gate, const void *up, const float *x,
                                   float *g, float *u, U rows, U k, U tg, U tu) {
    run_gate_up(gate, up, x, g, u, rows, k, tg, tu);
}

__device__ __forceinline__ void run_residual(const void *w, const float *x, float *y,
                                    U rows, U k, U kind) {
    U i = index1() / 32;
    if (i >= rows) return;
    float s = vector_dot(w, i * k, x, k, kind);
    if (threadIdx.x % 32 == 0) y[i] += s;
}

extern "C" __global__ void residual(const void *w, const float *x, float *y,
                                    U rows, U k, U kind) {
    run_residual(w, x, y, rows, k, kind);
}

// Match forward.greedy's first maximum, including ties across warps.
__device__ __forceinline__ void run_argmax(const float *x, U n, U *result) {
    __shared__ float best[128];
    __shared__ U ids[128];
    U lane = threadIdx.x;
    float v = x[0];
    U id = 0;
    for (U i = lane; i < n; i += 128) {
        float candidate = x[i];
        if (candidate > v) { v = candidate; id = i; }
    }
    best[lane] = v;
    ids[lane] = id;
    __syncthreads();
    for (U stride = 64; stride; stride /= 2) {
        if (lane < stride) {
            U other = lane + stride;
            if (best[other] > best[lane] ||
                (best[other] == best[lane] && ids[other] < ids[lane])) {
                best[lane] = best[other];
                ids[lane] = ids[other];
            }
        }
        __syncthreads();
    }
    if (lane == 0) *result = ids[0];
}

extern "C" __global__ void argmax(const float *x, U n, U *result) {
    run_argmax(x, n, result);
}

// Decode a contiguous slice of a resident table into F32.
extern "C" __global__ void unpack_rows(const void *w, float *y, U n, U kind) {
    U i = index1();
    if (i < n) y[i] = weight(w, i, kind);
}

// One warp per output row. Routing IDs stay on device. Invalid IDs have
// zero contribution and never index the bank.
extern "C" __global__ void gather_rows(const void *w, const float *x, float *y,
                                       const U *ids, U groups, U banks,
                                       U rows, U k, U kind, U per_group, unsigned long long stride) {
    U i = index1() / 32;
    if (i >= groups * rows) return;
    U group = i / rows, id = ids[group];
    float s = 0;
    if (id < banks) {
        auto *row = static_cast<const Byte *>(w) + stride * id;
        U at = (i % rows) * k;
        s = dot(row, at, per_group ? x + group * k : x, k, kind);
    }
    if (threadIdx.x % 32 == 0) y[i] = s;
}

// Gather embeddings or per-layer table rows by device-resident token IDs.
extern "C" __global__ void lookup_rows(const void *w, const U *ids, float *y,
                                       U rows, U k, U count, U kind, unsigned long long stride) {
    U i = index1();
    if (i >= count * k) return;
    U id = ids[i / k];
    y[i] = id < rows ? weight(static_cast<const Byte *>(w) + stride * id, i % k, kind) : 0.0f;
}

// One CTA computes 64 token rows × 128 outputs. A warp cooperatively
// loads one GGML group at a time. Padding makes transposed writes
// bank-conflict free. Keep all 64 results per thread in F32 registers.
template<U type>
__device__ __forceinline__ void prefill_impl(const void *w, const float *x, float *y,
                                   U rows, U k, U batch, U kind, float weights[][129], float inputs[][65]) {
    U out = (blockIdx.x % (rows / 128)) * 128;
    U first = (blockIdx.x / (rows / 128)) * 64;
    if (first >= batch) return;
    U t = threadIdx.x, lane = t % 32;
    U m = t % 16, n = t / 16;
    float sum[8][8] = {};
    #pragma unroll 1
    for (U base = 0; base < k; base += 32) {
        #pragma unroll 8
        for (U r = t / 32; r < 64; r += 4) {
            inputs[lane][r] = x[(first + r) * k + base + lane];
        }
        #pragma unroll 8
        for (U r = t / 32; r < 128; r += 4) {
            weights[lane][r] = weight(w, (out + r) * k + base + lane, type == 0 ? kind : type);
        }
        __syncthreads();
        #pragma unroll 4
        for (U j = 0; j < 32; ++j) {
            float v[8];
            #pragma unroll
            for (U i = 0; i < 8; ++i) v[i] = weights[j][m + i * 16];
            #pragma unroll
            for (U a = 0; a < 8; ++a) {
                float f = inputs[j][n + a * 8];
                #pragma unroll
                for (U i = 0; i < 8; ++i) sum[a][i] = __fmaf_rn(f, v[i], sum[a][i]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (U a = 0; a < 8; ++a) {
        #pragma unroll
        for (U i = 0; i < 8; ++i) y[(first + n + a * 8) * rows + out + m + i * 16] = sum[a][i];
    }
}

extern "C" __global__ void prefill(const void *w, const float *x, float *y,
                                   U rows, U k, U batch, U kind) {
    __shared__ float weights[32][129], inputs[32][65];
    if (kind == 12) prefill_impl<12>(w, x, y, rows, k, batch, kind, weights, inputs);
    else if (kind == 14) prefill_impl<14>(w, x, y, rows, k, batch, kind, weights, inputs);
    else prefill_impl<0>(w, x, y, rows, k, batch, kind, weights, inputs);
}

// A block computes a 32 by 32 query-key tile for a single head.
// All-future tiles return before loading K. Depth is a multiple of 32.
extern "C" __global__ void score_tile(const float *q, const float *keys, float *p,
                                      U heads, U head, U kv_heads, U seen, U batch,
                                      float scale) {
    U blocks = (seen + 31) / 32, queries = (batch + 31) / 32;
    U key = (blockIdx.x % blocks) * 32, first = (blockIdx.x / blocks % queries) * 32;
    U h = blockIdx.x / blocks / queries;
    if (key >= seen - batch + first + 32) return;
    U kh = h / (heads / kv_heads);
    U lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float qtile[32][33], ktile[32][33];
    float sums[8] = {};
    for (U off = 0; off < head; off += 32) {
        #pragma unroll
        for (U j = 0; j < 8; ++j) {
            U r = j * 4 + warp;
            qtile[lane][r] = first + r < batch ? q[((first + r) * heads + h) * head + off + lane] : 0;
            ktile[lane][r] = key + r < seen ? keys[((key + r) * kv_heads + kh) * head + off + lane] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (U j = 0; j < 32; ++j) {
            float v = ktile[j][lane];
            #pragma unroll
            for (U a = 0; a < 8; ++a) sums[a] = __fmaf_rn(v, qtile[j][a * 4 + warp], sums[a]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (U a = 0; a < 8; ++a) {
        U r = first + a * 4 + warp;
        if (r < batch && key + lane < seen - batch + r + 1)
            p[(r * heads + h) * seen + key + lane] = sums[a] * scale;
    }
}

// Use one warp per long row. Only the visible prefix has valid scores.
__device__ __forceinline__ void run_softmax_warp(float *p, U heads, U seen, U batch) {
    U h = index1() / 32;
    if (h >= heads * batch) return;
    U lane = threadIdx.x % 32, n = seen - batch + h / heads + 1;
    float *row = p + h * seen;
    float top = row[0];
    for (U i = lane; i < n; i += 32) top = fmaxf(top, row[i]);
    for (U i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(mask, top, i));
    double sum = 0;
    for (U i = lane; i < n; i += 32) {
        float v = expf(row[i] - top);
        row[i] = v;
        sum += v;
    }
    for (U i = 16; i; i >>= 1) sum += __shfl_xor_sync(mask, sum, i);
    float inv = float(1.0 / sum);
    for (U i = lane; i < n; i += 32) row[i] *= inv;
}

extern "C" __global__ void softmax_warp(float *p, U heads, U seen, U batch) {
    run_softmax_warp(p, heads, seen, batch);
}

#include "group.cuh"
#include "batched.cuh"
#include "prompt.cuh"

// The first page contains slot numbers. Each subsequent payload is an
// up/down pair packed by the host gather. Banks may exceed four GiB.
extern "C" __global__ void scatter_pairs(const U *buffer, U *up, U *down, U a, U b, U count) {
    const U i=index1();
    if (i >= (a+b)*count) return;
    const U pos=i/(a+b), offset=i%(a+b);
    const unsigned long long slot=buffer[pos];
    const U value=buffer[1024+i];
    if (offset<a) up[slot*a+offset]=value;
    else down[slot*b+(offset-a)]=value;
}

// A captured decode step reads position and token on device. The visible
// prefix controls the same score, softmax and value loops as eager decode.
extern "C" __global__ void seed_exact(U *cursor, const U *ids, U token, U pos) {
    if (index1() == 0) {
        cursor[0] = pos;
        cursor[1] = token == mask ? ids[0] : token;
    }
}

extern "C" __global__ void rotate_exact(float *q, const float *k, const float *v,
    float *keys, float *values, const float *table, const U *cursor, U head, U e, U kv) {
    U i = 2 * index1();
    if (i >= e + kv) return;
    const bool key = i >= e;
    if (key) i -= e;
    const float *src = key ? k : q;
    const U pos = cursor[0], at = pos * head + i % head;
    const float c = table[at], s = table[at + 1], a = src[i], b = src[i + 1];
    float *dest = key ? keys + pos * kv : q;
    dest[i] = a * c - b * s;
    dest[i + 1] = a * s + b * c;
    if (key) {
        values[pos * kv + i] = v[i];
        values[pos * kv + i + 1] = v[i + 1];
    }
}

extern "C" __global__ void scores_exact(const float *q, const float *keys, float *scores,
    U heads, U head, U kv_heads, const U *cursor, float scale) {
    run_scores(q, keys, scores, heads, head, kv_heads, cursor[0] + 1, 1, scale);
}

extern "C" __global__ void softmax_exact(float *scores, U heads, const U *cursor) {
    const U seen = cursor[0] + 1;
    if (seen < 64) run_softmax(scores, heads, seen, 1);
    else run_softmax_warp(scores, heads, seen, 1);
}

extern "C" __global__ void attend_exact(const float *scores, const float *values, float *out,
    U heads, U head, U kv_heads, const U *cursor) {
    run_attend(scores, values, out, heads, head, kv_heads, cursor[0] + 1, 1);
}

#include "best.cuh"
#include "cached.cuh"
