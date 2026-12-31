// Fast mode's router: F32 rows times F32 tokens with TF32 tensor cores, for compute capability 8.0 and later.
// One block takes 64 rows, 64 tokens and one piece of each row; `router_sum` adds the pieces in order.
// Refresh the embedded PTX with `make router`.
using U = unsigned;

static __device__ __forceinline__ U at(const void *p) { return static_cast<U>(__cvta_generic_to_shared(p)); }
static __device__ __forceinline__ void copy16(const void *to, const float *from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(at(to)), "l"(from) : "memory");
}
static __device__ __forceinline__ void load4(float *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]) : "r"(at(p)));
}
static __device__ __forceinline__ U tf32(float v) {
    U r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}
static __device__ __forceinline__ void mul(float *s, const U *a, const U *b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Sixteen columns of every row and token. The pitch keeps eight neighbouring rows in different memory banks.
struct __align__(16) Stage { float w[64][20], x[64][20]; };

static __device__ __forceinline__ void fetch(Stage &s, const float *w, const float *x, U tokens, U k, U pos) {
    #pragma unroll
    for (U i = threadIdx.x; i < 64 * 4; i += 128) {
        const U row = i / 4, col = i % 4 * 4;
        copy16(&s.w[row][col], w + row * k + pos + col);
        // Past the last token its row is read again; those results are not stored.
        copy16(&s.x[row][col], x + (unsigned long long) min(row, tokens - 1) * k + pos + col);
    }
}

// out[piece][token][row] for `cut` columns a piece. Rows come in 64s, columns in 16s.
extern "C" __global__ void __launch_bounds__(128) router_tile(const float *w, const float *x, float *out, U rows, U k, U n, U cut) {
    __shared__ Stage stages[4];
    const U wide = rows / 64, high = (n + 63) / 64, tile = blockIdx.x % (wide * high), piece = blockIdx.x / (wide * high);
    const U br = tile % wide * 64, bt = tile / wide * 64, tokens = min(64u, n - bt);
    const U warp = threadIdx.x / 32, lane = threadIdx.x % 32, wr = warp % 2 * 32, wt = warp / 2 * 32;
    w += (unsigned long long) br * k + piece * cut;
    x += (unsigned long long) bt * k + piece * cut;
    float acc[2][4][4] = {};
    #pragma unroll
    for (U i = 0; i < 3; ++i) {
        if (i * 16 < cut) fetch(stages[i], w, x, tokens, k, i * 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (U step = 0; step < cut / 16; ++step) {
        // Two later groups may still be on their way.
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        if (step + 3 < cut / 16) fetch(stages[(step + 3) % 4], w, x, tokens, k, (step + 3) * 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const Stage &s = stages[step % 4];
        #pragma unroll
        for (U h = 0; h < 2; ++h) {
            U a[2][4], b[2][4];
            #pragma unroll
            for (U i = 0; i < 2; ++i) {
                float v[4];
                load4(v, &s.w[wr + 16 * i + lane % 16][8 * h + 4 * (lane / 16)]);
                #pragma unroll
                for (U j = 0; j < 4; ++j) a[i][j] = tf32(v[j]);
                load4(v, &s.x[wt + 16 * i + lane % 8 + 8 * (lane / 16)][8 * h + 4 * (lane / 8 % 2)]);
                #pragma unroll
                for (U j = 0; j < 4; ++j) b[i][j] = tf32(v[j]);
            }
            #pragma unroll
            for (U i = 0; i < 2; ++i) {
                #pragma unroll
                for (U j = 0; j < 4; ++j) mul(acc[i][j], a[i], b[j / 2] + 2 * (j % 2));
            }
        }
    }
    out += (unsigned long long) piece * n * rows;
    #pragma unroll
    for (U j = 0; j < 4; ++j) {
        #pragma unroll
        for (U h = 0; h < 4; ++h) {
            const U t = wt + 8 * j + 2 * (lane % 4) + h % 2;
            if (t >= tokens) continue;
            #pragma unroll
            for (U i = 0; i < 2; ++i) out[(unsigned long long) (bt + t) * rows + br + wr + 16 * i + lane / 4 + 8 * (h / 2)] = acc[i][j][h];
        }
    }
}

extern "C" __global__ void router_sum(const float *parts, float *y, U count, U pieces) {
    const U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = parts[i];
    for (U p = 1; p < pieces; ++p) v += parts[(unsigned long long) p * count + i];
    y[i] = v;
}
