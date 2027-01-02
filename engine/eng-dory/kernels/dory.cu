// Dory 2's own steps, exact mode, for rows of several chats at once. Products come from the driver.
// Launches are rounded up to whole blocks of 128 threads.
#include <cuda_fp16.h>
typedef unsigned U;
typedef unsigned long long L;
#define BLOCK 128

// Where a row of the step belongs: its chat's place, its position there and its place in this call.
struct Row { U place, pos, at; };
// The rows one chat has in the step.
struct Part { U first, count, place; };

__device__ __forceinline__ L index1() { return (L) blockIdx.x * blockDim.x + threadIdx.x; }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

template<class T> __device__ __forceinline__ T warp_sum(T v) {
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

// out = x * gain + shift [+ more * mix], with each row's own entry of the tables. shift, more and
// mix may be null.
extern "C" __global__ void dory_shift(const float *x, const float *gain, const float *shift, const float *more, const float *mix,
                                      const U *told, float *out, U width, U n) {
    const L i = index1();
    if (i >= (L) n * width) return;
    const L at = (L) told[i / width] * width + i % width;
    float v = x[i] * gain[at];
    if (shift) v += shift[at];
    if (more) v += more[i] * mix[at];
    out[i] = v;
}

// out = a + b [* gate of the row], or a copy of a. b and gate may be null.
extern "C" __global__ void dory_add(const float *a, const float *b, const float *gate, const U *told, float *out, U width, U n) {
    const L i = index1();
    if (i >= (L) n * width) return;
    out[i] = !b ? a[i] : a[i] + (gate ? b[i] * gate[(L) told[i / width] * width + i % width] : b[i]);
}

// The feed-forward layers' curve: the square of what is above zero.
extern "C" __global__ void dory_square(float *x, L count) {
    const L i = index1();
    if (i < count) x[i] = x[i] > 0.0f ? x[i] * x[i] : 0.0f;
}

// Moves the state towards what the loop made of it.
extern "C" __global__ void dory_update(float *state, const float *y, const float *step, const float *bias, const float *rate,
                                       const float *leave, const U *told, U width, U n) {
    const L i = index1();
    if (i >= (L) n * width) return;
    const U j = i % width;
    const float next = state[i] + sigmoid(step[i] + bias[j]) * rate[j] * (y[i] - state[i]);
    state[i] += (next - state[i]) * leave[(L) told[i / width] * width + j];
}

// Copies the wanted rows next to each other.
extern "C" __global__ void dory_pick(const float *x, const U *ids, float *out, U width, U n) {
    const L i = index1();
    if (i < (L) n * width) out[i] = x[(L) ids[i / width] * width + i % width];
}

// The largest value of each row, one block a row: its place, the lowest on a tie, then its bits.
extern "C" __global__ void dory_best(const float *x, U *out, U width, U n) {
    __shared__ float most[BLOCK];
    __shared__ U at[BLOCK];
    const L b = blockIdx.x;
    if (b >= n || blockDim.x != BLOCK) return;
    const U me = threadIdx.x;
    x += b * width;
    float v = x[0];
    U id = 0;
    for (U j = me; j < width; j += BLOCK) if (x[j] > v) { v = x[j]; id = j; }
    most[me] = v; at[me] = id;
    __syncthreads();
    for (U step = BLOCK / 2; step; step /= 2) {
        if (me < step) {
            const U o = me + step;
            if (most[o] > most[me] || (most[o] == most[me] && at[o] < at[me])) { most[me] = most[o]; at[me] = at[o]; }
        }
        __syncthreads();
    }
    if (me == 0) { out[2 * b] = at[0]; out[2 * b + 1] = __float_as_uint(most[0]); }
}

// Puts each row's keys or values in its chat's cache.
template<class T> __device__ __forceinline__ void store(const float *x, const Row *rows, T *cache, U context, U width, U n) {
    const L i = index1();
    if (i >= (L) n * width) return;
    const Row r = rows[i / width];
    cache[((L) r.place * context + r.pos) * width + i % width] = (T) x[i];
}
extern "C" __global__ void dory_store(const float *x, const Row *rows, float *cache, U context, U width, U n) { store(x, rows, cache, context, width, n); }
extern "C" __global__ void dory_store_half(const float *x, const Row *rows, __half *cache, U context, U width, U n) { store(x, rows, cache, context, width, n); }

// One block for each row and head: scores against everything its chat has kept, softmax, and the
// weighted values. `p` holds `context` scores for each block.
template<class T> __device__ __forceinline__ void attend(const float *q, const T *keys, const T *values, const Row *rows, float *p, float *out,
                                                        U heads, U head, U kv_heads, U context, U n, double *part) {
    const L b = blockIdx.x;
    if (b >= (L) n * heads || blockDim.x != BLOCK) return;
    const U me = threadIdx.x, lane = me % 32, warp = me / 32, h = b % heads;
    const Row r = rows[b / heads];
    const U seen = r.pos + 1, kv = kv_heads * head;
    const L from = (L) r.place * context * kv + h / (heads / kv_heads) * head;
    keys += from; values += from; p += b * context; q += b * head; out += b * head;
    const float shrink = 1.0f / sqrtf((float) head);
    float most = -INFINITY;
    for (U t = warp; t < seen; t += BLOCK / 32) {
        double sum = 0;
        for (U j = lane; j < head; j += 32) sum += (double) q[j] * (float) keys[(L) t * kv + j];
        const float s = (float) warp_sum(sum) * shrink;
        most = fmaxf(most, s);
        if (lane == 0) p[t] = s;
    }
    if (lane == 0) part[warp] = most;
    __syncthreads();
    most = (float) fmax(fmax(part[0], part[1]), fmax(part[2], part[3]));
    __syncthreads();
    double sum = 0;
    for (U t = me; t < seen; t += BLOCK) { p[t] = expf(p[t] - most); sum += p[t]; }
    sum = warp_sum(sum);
    if (lane == 0) part[warp] = sum;
    __syncthreads();
    const float inv = (float) (1.0 / (part[0] + part[1] + part[2] + part[3]));
    for (U j = me; j < head; j += BLOCK) {
        float v = 0;
        for (U t = 0; t < seen; ++t) v = fmaf(p[t] * inv, (float) values[(L) t * kv + j], v);
        out[j] = v;
    }
}
#define ATTEND(name, T) \
extern "C" __global__ void name(const float *q, const T *keys, const T *values, const Row *rows, float *p, float *out, \
                                U heads, U head, U kv_heads, U context, U n) { \
    __shared__ double part[BLOCK / 32]; \
    attend(q, keys, values, rows, p, out, heads, head, kv_heads, context, n, part); \
}
ATTEND(dory_attend, float)
ATTEND(dory_attend_half, __half)

// One step of eight sums at once: the lanes with bit `d` clear go on with `a`, the others with `b`.
// Each adds the two numbers warp_sum would add there.
__device__ __forceinline__ double fold(double a, double b, U lane, U d) {
    const bool second = lane & d;
    return (second ? b : a) + __shfl_xor_sync(0xffffffff, second ? a : b, d);
}

#define GROUP 3u
#define CELLS 8u

// As `attend`, with its bits, for the three heads that share keys and values: one block for each row
// and three heads, so a cell is read once for them. `p` holds `room` scores a head, at least as many
// as any row of the call sees. A head has BLOCK channels.
template<class T> __device__ __forceinline__ void attend_shared(const float *q, const T *keys, const T *values, const Row *rows, float *p, float *out,
                                                               U kv_heads, U context, U room, U n, double (*part)[BLOCK / 32]) {
    const L b = blockIdx.x;
    if (b >= (L) n * kv_heads || blockDim.x != BLOCK) return;
    const U me = threadIdx.x, lane = me % 32, warp = me / 32, kv = kv_heads * BLOCK;
    const Row r = rows[b / kv_heads];
    const U seen = r.pos + 1;
    const L from = (L) r.place * context * kv + b % kv_heads * BLOCK;
    keys += from; values += from; p += b * GROUP * room; q += b * GROUP * BLOCK; out += b * GROUP * BLOCK;
    const float shrink = 1.0f / sqrtf((float) BLOCK);
    float ask[GROUP][BLOCK / 32], most[GROUP];
    #pragma unroll
    for (U g = 0; g < GROUP; ++g) {
        most[g] = -INFINITY;
        #pragma unroll
        for (U j = 0; j < BLOCK / 32; ++j) ask[g][j] = q[g * BLOCK + 32 * j + lane];
    }
    // The cell whose sum ends in this lane.
    const U mine = (lane >> 4 & 1) + 2 * (lane >> 3 & 1) + 4 * (lane >> 2 & 1);
    for (U t = warp; t < seen; t += CELLS * (BLOCK / 32)) {
        double sum[GROUP][CELLS];
        #pragma unroll
        for (U c = 0; c < CELLS; ++c) {
            const U cell = t + c * (BLOCK / 32);
            float key[BLOCK / 32];
            #pragma unroll
            for (U j = 0; j < BLOCK / 32; ++j) key[j] = cell < seen ? (float) keys[(L) cell * kv + 32 * j + lane] : 0.0f;
            #pragma unroll
            for (U g = 0; g < GROUP; ++g) {
                double s = 0;
                #pragma unroll
                for (U j = 0; j < BLOCK / 32; ++j) s += (double) ask[g][j] * key[j];
                sum[g][c] = s;
            }
        }
        const U cell = t + mine * (BLOCK / 32);
        #pragma unroll
        for (U g = 0; g < GROUP; ++g) {
            double *s = sum[g];
            #pragma unroll
            for (U c = 0; c < 4; ++c) s[c] = fold(s[2 * c], s[2 * c + 1], lane, 16);
            #pragma unroll
            for (U c = 0; c < 2; ++c) s[c] = fold(s[2 * c], s[2 * c + 1], lane, 8);
            double v = fold(s[0], s[1], lane, 4);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            v += __shfl_xor_sync(0xffffffff, v, 1);
            if (cell < seen) {
                const float score = (float) v * shrink;
                most[g] = fmaxf(most[g], score);
                if (lane % 4 == 0) p[g * room + cell] = score;
            }
        }
    }
    #pragma unroll
    for (U g = 0; g < GROUP; ++g) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) most[g] = fmaxf(most[g], __shfl_xor_sync(0xffffffff, most[g], d));
        if (lane == 0) part[g][warp] = most[g];
    }
    __syncthreads();
    #pragma unroll
    for (U g = 0; g < GROUP; ++g) most[g] = (float) fmax(fmax(part[g][0], part[g][1]), fmax(part[g][2], part[g][3]));
    __syncthreads();
    #pragma unroll
    for (U g = 0; g < GROUP; ++g) {
        float *w = p + g * room;
        double sum = 0;
        for (U t = me; t < seen; t += BLOCK) { w[t] = expf(w[t] - most[g]); sum += w[t]; }
        sum = warp_sum(sum);
        if (lane == 0) part[g][warp] = sum;
    }
    __syncthreads();
    float inv[GROUP], v[GROUP];
    #pragma unroll
    for (U g = 0; g < GROUP; ++g) {
        inv[g] = (float) (1.0 / (part[g][0] + part[g][1] + part[g][2] + part[g][3]));
        v[g] = 0;
    }
    // All loads of a piece go out before its sums. Cells still come in their order.
    for (U t = 0; t < seen; t += CELLS) {
        float cell[CELLS], w[GROUP][CELLS];
        #pragma unroll
        for (U c = 0; c < CELLS; ++c) {
            const U at = min(t + c, seen - 1);
            cell[c] = (float) values[(L) at * kv + me];
            #pragma unroll
            for (U g = 0; g < GROUP; ++g) w[g][c] = p[g * room + at];
        }
        #pragma unroll
        for (U c = 0; c < CELLS; ++c) {
            if (t + c >= seen) break;
            #pragma unroll
            for (U g = 0; g < GROUP; ++g) v[g] = fmaf(w[g][c] * inv[g], cell[c], v[g]);
        }
    }
    #pragma unroll
    for (U g = 0; g < GROUP; ++g) out[g * BLOCK + me] = v[g];
}
#define ATTEND_SHARED(name, T) \
extern "C" __global__ void name(const float *q, const T *keys, const T *values, const Row *rows, float *p, float *out, \
                                U kv_heads, U context, U room, U n) { \
    __shared__ double part[GROUP][BLOCK / 32]; \
    attend_shared(q, keys, values, rows, p, out, kv_heads, context, room, n, part); \
}
ATTEND_SHARED(dory_attend_shared, float)
ATTEND_SHARED(dory_attend_shared_half, __half)

// Causal convolution of the values, keys and query side by side, over the chat's earlier inputs.
extern "C" __global__ void dory_convolve(const float *v, const float *k, const float *q, const float *taps, const float *past,
                                         const Row *rows, float *out, U all_v, U all_k, U all_q, U count, U n) {
    const L i = index1();
    const U cd = all_v + all_k + all_q;
    if (i >= (L) n * cd) return;
    const U t = i / cd, c = i % cd;
    const Row r = rows[t];
    const U width = c < all_v ? all_v : c < all_v + all_k ? all_k : all_q;
    const float *x = c < all_v ? v + c : c < all_v + all_k ? k + (c - all_v) : q + (c - all_v - all_k);
    past += (L) r.place * (count - 1) * cd + c;
    float sum = 0;
    for (U j = 0; j < count; ++j) {
        const U back = count - 1 - j;
        sum += (back <= r.at ? x[(L) (t - back) * width] : past[(L) (count - 1 + r.at - back) * cd]) * taps[(L) c * count + j];
    }
    out[i] = silu(sum);
}

// Moves each chat's earlier inputs on by its rows. One thread a chat and channel, oldest first.
extern "C" __global__ void dory_keep(const float *v, const float *k, const float *q, float *past, const Part *parts,
                                     U all_v, U all_k, U all_q, U count, U n) {
    const L i = index1();
    const U cd = all_v + all_k + all_q;
    if (i >= (L) n * cd) return;
    const Part p = parts[i / cd];
    const U c = i % cd, kept = count - 1;
    const U width = c < all_v ? all_v : c < all_v + all_k ? all_k : all_q;
    const float *x = c < all_v ? v + c : c < all_v + all_k ? k + (c - all_v) : q + (c - all_v - all_k);
    past += (L) p.place * kept * cd + c;
    for (U r = 0; r < kept; ++r) {
        const U from = r + p.count;
        past[(L) r * cd] = from < kept ? past[(L) from * cd] : x[(L) (p.first + from - kept) * width];
    }
}

// Every `width` values divided by their length, a warp each. With `gain`, by their mean size
// instead, and then times the gain of the row's group. After `groups` of them the next starts
// `stride` values on.
extern "C" __global__ void dory_unit(float *x, const float *gain, U width, U groups, U stride, float eps, L count) {
    const L i = index1() / 32;
    if (i >= count) return;
    x += i / groups * stride + i % groups * width;
    if (gain) gain += i % groups * width;
    double sum = 0;
    for (U j = threadIdx.x % 32; j < width; j += 32) sum += (double) (x[j] * x[j]);
    const float all = (float) warp_sum(sum);
    const float scale = 1.0f / sqrtf(gain ? all / (float) width + eps : all + eps);
    for (U j = threadIdx.x % 32; j < width; j += 32) x[j] *= gain ? scale * gain[j] : scale;
}

// The delta product, taking each chat's rows in order. `conv` holds the values and keys of every
// step, then the query. Each warp keeps one value row in registers through all tokens, so a single
// chat fills the card too: ceil(value / warps) blocks for each chat and value head. A key has at most
// 256 columns. Loops of a fixed length keep `row` out of memory.
#define EACH _Pragma("unroll") for (U i = 0, j = lane; i < 8; ++i, j += 32) if (j < key)
extern "C" __global__ void dory_delta(const float *conv, const float *alpha, const float *beta, const float *z, const float *a, const float *dt,
                                      float *state, const Part *parts, float *out, U heads, U groups, U key, U value, U steps, U n) {
    const U lane = threadIdx.x % 32, warps = blockDim.x / 32, cuts = (value + warps - 1) / warps;
    const L b = blockIdx.x / cuts;
    const U r = blockIdx.x % cuts * warps + threadIdx.x / 32;
    if (b >= (L) n * heads || key > 256 || r >= value) return;
    const Part p = parts[b / heads];
    const U h = b % heads;
    const U vd = heads * value, kd = groups * key, cd = steps * vd + (steps + 1) * kd, group = h / (heads / groups) * key;
    const float shrink = 1.0f / sqrtf((float) key);
    state += (((L) p.place * heads + h) * value + r) * key;
    float row[8];
    EACH row[i] = state[j];
    for (U t = p.first; t < p.first + p.count; ++t) {
        const float *c = conv + (L) t * cd, *keys = c + steps * vd + group, *q = keys + steps * kd;
        const float g = alpha[(L) t * heads + h] + dt[h];
        const float keep = expf((g > 20.0f ? g : log1pf(expf(g))) * a[h]);
        EACH row[i] *= keep;
        for (U s = 0; s < steps; ++s) {
            const float *k = keys + s * kd;
            float sum = 0;
            EACH sum = fmaf(row[i], k[j], sum);
            const float by = (c[s * vd + h * value + r] - warp_sum(sum)) * sigmoid(beta[((L) t * steps + s) * heads + h]);
            EACH row[i] = fmaf(k[j], by, row[i]);
        }
        float sum = 0;
        EACH sum = fmaf(row[i], q[j], sum);
        sum = warp_sum(sum) * shrink;
        const L at = (L) t * vd + h * value + r;
        if (lane == 0) out[at] = sum * silu(z[at]);
    }
    EACH state[j] = row[i];
}
#undef EACH
