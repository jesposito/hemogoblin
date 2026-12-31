// Unsigned ranks sort higher logits first, with lower token ids first on
// ties. Signed zeros compare equal. The returned logit keeps its raw bits.
using U = unsigned;
using Rank = unsigned long long;
static constexpr U none = ~0u;
static constexpr U invalid = none - 1u;

static __device__ __forceinline__ Rank rank_of(float x, U id) {
    U bits = __float_as_uint(x);
    if (x == 0.0f) bits = 0;
    bits ^= bits >> 31 ? ~0u : 0x80000000u;
    return (Rank(bits) << 32) | ~id;
}

// Each warp publishes its best rank. All warps reduce the same eight
// entries, then wait until the shared array can be reused.
static __device__ __forceinline__ Rank winner(Rank x) {
    __shared__ Rank peaks[8];
    U lane = threadIdx.x & 31;
    #pragma unroll
    for (int d=16; d; d>>=1) x = max(x, __shfl_down_sync(~0u, x, d));
    if (!lane) peaks[threadIdx.x >> 5] = x;
    __syncthreads();
    x = peaks[lane % (blockDim.x >> 5)];
    #pragma unroll
    for (int d=4; d; d>>=1) x = max(x, __shfl_down_sync(~0u, x, d));
    __syncthreads();
    return __shfl_sync(~0u, x, 0);
}

// Each group of 2,048 logits contributes at most k candidates. Keep eight
// per thread in order, consuming only the winning thread's leader each time.
extern "C" __global__ void top_groups(const float *row, U n, U k, U *ids) {
    U group = blockIdx.x;
    bool bad = false;
    Rank local[8] = {};
    #pragma unroll
    for (U i = 0; i < 8; ++i) {
        U id = 2048 * group + threadIdx.x + 256 * i;
        float x = id < n ? row[id] : 0.0f;
        bad |= isnan(x);
        Rank value = id < n ? rank_of(x, id) : 0;
        #pragma unroll
        for (U j = 0; j < i; ++j) {
            Rank prior = local[j];
            local[j] = max(prior, value);
            value = min(prior, value);
        }
        local[i] = value;
    }
    if (__syncthreads_or(bad)) {
        if (!threadIdx.x) ids[group] = invalid;
        return;
    }
    for (U at = 0; at < k; ++at) {
        Rank best = winner(local[0]);
        if (!threadIdx.x) ids[group + at * gridDim.x] = ~U(best);
        if (best == local[0]) {
            #pragma unroll
            for (U j = 0; j < 7; ++j) local[j] = local[j+1];
            local[7] = 0;
        }
    }
}

// Merge up to 128 sorted groups. One reader advances per emitted token.
// A NaN asks the caller to sample the complete, already computed row.
extern "C" __global__ void top_join(const float *row, U groups, U k, const U *ids, U *out) {
    U group = threadIdx.x;
    U id = group < groups ? ids[group] : none;
    if (__syncthreads_or(id == invalid)) {
        if (group < 2 * k) out[group] = invalid;
        return;
    }
    U cursor = 0;
    Rank current = id == none ? 0 : rank_of(row[id], id);
    for (U at = 0; at < k; ++at) {
        Rank best = winner(current);
        if (best == current) {
            out[2*at] = id;
            out[2*at+1] = __float_as_uint(row[id]);
            if (++cursor < k) {
                id = ids[group + cursor * groups];
                current = id == none ? 0 : rank_of(row[id], id);
            }
        }
    }
}
