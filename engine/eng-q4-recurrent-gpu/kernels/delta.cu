// One 128-thread block owns one value head through the entire chunk.
// Q and K have private copies of their three raw samples per value head.
// This lets each block advance independently, including at a chunk boundary.
#include "common.cuh"

// Strides in floats allow the input projections to share a single launch
// when the GGML encodings match. Parameters contain taps, A, dt bias and norm.
template<bool verify>
__device__ __forceinline__ void advance(const float *qkv, const float *z, const float *beta,
        const float *alpha, U sqkv, U sz, U sb, U sa, const float *params,
        float *state, float *out, U d, U keys, float eps, U flags, U batch, float *snapshots, U stride) {
    const U i = threadIdx.x, lane = i % 32, h = blockIdx.x, heads = gridDim.x;
    const bool reset = flags & 1, q35 = flags & 2;
    const U qi = (h % keys)*d+i, ki = keys*d+qi, vi = 2*keys*d+h*d+i;
    const float *a = params + 4*(2*keys+heads)*d;
    const float *dt = a + heads, *norm = dt + heads;
    float *history = state + h*9*d;
    float *matrix = state + heads*9*d + h*d*d;
    Channel qc, kc, vc;
    if (i < d) {
        qc.load(history+i, d, params+4*qi, reset);
        kc.load(history+3*d+i, d, params+4*ki, reset);
        vc.load(history+6*d+i, d, params+4*vi, reset);
    }
    __shared__ float q[128], k[128], v[128], o[128], keep, b;
    __shared__ double partial[4];
    const float scale = 1.f / sqrtf(float(d));
    for (U t = 0; t < batch; ++t) {
        // Slot snapshots use token-major order for a contiguous restore.
        // The non-verifying entry removes all checkpoint traffic at compile time.
        float *mark = verify ? snapshots + t*stride : nullptr;
        if (verify && i < d) {
            float *dst = mark + h*9*d + i;
            qc.save(dst, d);
            kc.save(dst+3*d, d);
            vc.save(dst+6*d, d);
        }
        if (i == 0) {
            const float x = alpha[t*sa+h] + dt[h];
            keep = expf(a[h] * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))));
            b = sigmoid(beta[t*sb+h]);
        }
        float q0 = 0.f, k0 = 0.f;
        if (i < d) {
            q0 = qc.next(qkv[t*sqkv+qi]);
            k0 = kc.next(qkv[t*sqkv+ki]);
            v[i] = vc.next(qkv[t*sqkv+vi]);
        }
        q[i] = q0 * inv_length(squares(q0, partial), eps, q35);
        k[i] = k0 * inv_length(squares(k0, partial), eps, q35);
        __syncthreads();

        // Four independent accumulators per lane, then the same 8-wide
        // reduction as finish(). Each warp now handles four value rows.
        if (d == 128) {
            const U x = lane % 8;
            for (U r = i / 8; r < 128; r += 16) {
                float row[16], sums[4] = {};
                #pragma unroll
                for (U j = 0; j < 16; ++j) {
                    const U col = 8*j+x;
                    const float previous = reset && t == 0 ? 0.f : matrix[r*128+col];
                    if (verify) mark[heads*9*d + h*d*d + r*128+col] = previous;
                    row[j] = keep * previous;
                    sums[j%4] = __fmaf_rn(row[j], k[col], sums[j%4]);
                }
                const float correction = b * (v[r] - sum8(sums));
                float dots[4] = {};
                #pragma unroll
                for (U j = 0; j < 16; ++j) {
                    const U col = 8*j+x;
                    const float value = row[j] + correction*k[col];
                    matrix[r*128+col] = value;
                    dots[j%4] = __fmaf_rn(value, q[col], dots[j%4]);
                }
                const float result = sum8(dots);
                if (!x) o[r] = result * scale;
            }
        } else {
            // A warp owns a whole value row. Hold its decayed values in registers
            // across the prediction and correction so the row is read only once.
            for (U r = i / 32; r < d; r += 4) {
                float row[4], prediction = 0.f;
                #pragma unroll
                for (U j = 0; j < 4; ++j) {
                    const U col = 32*j+lane;
                    if (col < d) {
                        float previous = reset && t == 0 ? 0.f : matrix[r*d+col];
                        if (verify) mark[heads*9*d + h*d*d + r*d+col] = previous;
                        row[j] = keep * previous;
                        prediction = __fmaf_rn(row[j], k[col], prediction);
                    }
                }
                const float pred = finish(prediction);
                const float correction = b * (v[r] - __shfl_sync(mask, pred, 0));
                float result = 0.f;
                #pragma unroll
                for (U j = 0; j < 4; ++j) {
                    const U col = 32*j+lane;
                    if (col < d) {
                        float value = row[j] + correction*k[col];
                        matrix[r*d+col] = value;
                        result = __fmaf_rn(value, q[col], result);
                    }
                }
                result = finish(result);
                if (!lane) o[r] = result * scale;
            }
        }
        __syncthreads();
        const float y = i < d ? o[i] : 0.f;
        const float inv = 1.f / sqrtf(float(squares(y, partial) / d) + eps);
        if (i < d) {
            float gate = z[t*sz+h*d+i];
            out[(t*heads+h)*d+i] = y*inv*norm[i]*(q35 ? silu(gate) : sigmoid(gate));
        }
    }
    if (i < d) {
        qc.save(history+i, d);
        kc.save(history+3*d+i, d);
        vc.save(history+6*d+i, d);
    }
}

extern "C" __global__ void delta(const float *qkv, const float *z, const float *beta,
        const float *alpha, U sqkv, U sz, U sb, U sa, const float *params,
        float *state, float *out, U d, U keys, float eps, U flags, U batch) {
    advance<false>(qkv, z, beta, alpha, sqkv, sz, sb, sa, params, state, out, d, keys, eps, flags, batch, nullptr, 0);
}

extern "C" __global__ void delta_verify(const float *qkv, const float *z, const float *beta,
        const float *alpha, U sqkv, U sz, U sb, U sa, const float *params,
        float *state, float *out, U d, U keys, float eps, U flags, U batch,
        float *snapshots, U stride) {
    advance<true>(qkv, z, beta, alpha, sqkv, sz, sb, sa, params, state, out, d, keys, eps, flags, batch, snapshots, stride);
}

// For a wide prefill, the gated scratch is large enough to hold all
// normalized Q/K columns. One block owns one query or key head at one
// position. Read the three raw predecessors from this chunk or history.
// Replace alpha and beta in the projected scratch with decay and strength.
extern "C" __global__ void delta_prepare(float *qkv, const float *z, float *beta,
        float *alpha, U sqkv, U sz, U sb, U sa, const float *params,
        float *state, float *out, U d, U keys, float eps, U flags, U batch) {
    const U i = threadIdx.x, heads = gridDim.x/batch;
    const U h = blockIdx.x % heads, t = blockIdx.x / heads;
    if (!i) {
        const float *a = params + 4*(2*keys+heads)*128;
        const float u = alpha[t*sa+h] + a[heads+h];
        const float g = a[h] * (fmaxf(u, 0.f) + log1pf(expf(-fabsf(u))));
        alpha[t*sa+h] = flags&4 ? g : expf(g);
        beta[t*sb+h] = sigmoid(beta[t*sb+h]);
    }
    if (h >= 2*keys) return;
    const U col = h*128+i;
    const float *past = state + (h%keys*9 + (h>=keys ? 3 : 0))*128+i;
    const float *current = qkv + t*sqkv + col;
    const bool zero = flags & 1;
    const float a = t>=3 ? current[-3*int(sqkv)] : (zero ? 0.f : past[t*128]);
    const float b = t>=2 ? current[-2*int(sqkv)] : (zero ? 0.f : past[(t+1)*128]);
    const float c = t>=1 ? current[-int(sqkv)] : (zero ? 0.f : past[2*128]);
    const float4 w = reinterpret_cast<const float4 *>(params)[col];
    const float y = silu(a*w.x+b*w.y+c*w.z+*current*w.w);
    __shared__ double partial[4];
    out[t*heads*128+col] = y * inv_length(squares(y, partial), eps, flags&2);
}

// A group of eight lanes owns one value row over the entire sequence.
// Only its first lane reads V before replacing it with the readout. No
// other row needs that sample. The matrix stays in registers between
// tokens, retaining the reduction order of advance<false>.
extern "C" __global__ void delta_chain(float *qkv, const float *z, const float *beta,
        const float *alpha, U sqkv, U sz, U sb, U sa, const float *params,
        float *state, float *out, U d, U keys, float eps, U flags, U batch) {
    const U x = threadIdx.x%8, r = blockIdx.x%8*16+threadIdx.x/8;
    const U heads = gridDim.x/8, h = blockIdx.x/8;
    const U vi = (2*keys+h)*128+r;
    float *hist = state + (h*9+6)*128+r;
    float *matrix = state + heads*9*128 + (h*128+r)*128+x;
    Channel vc;
    vc.load(hist, 128, params+4*vi, flags&1);
    float row[16];
    #pragma unroll
    for (U j=0; j<16; ++j) row[j] = flags&1 ? 0.f : matrix[8*j];
    for (U t=0; t<batch; ++t) {
        const float keep = alpha[t*sa+h], b = beta[t*sb+h];
        const float *q = out + (t*heads + h%keys)*128+x;
        const float *k = q + keys*128;
        const float value = vc.next(__shfl_sync(mask, x ? 0.f : qkv[t*sqkv+vi], 0, 8));
        float sums[4] = {};
        #pragma unroll
        for (U j=0; j<16; ++j) {
            row[j] *= keep;
            sums[j%4] = __fmaf_rn(row[j], k[8*j], sums[j%4]);
        }
        const float correction = b * (value - sum8(sums));
        float dots[4] = {};
        #pragma unroll
        for (U j=0; j<16; ++j) {
            row[j] += correction*k[8*j];
            dots[j%4] = __fmaf_rn(row[j], q[8*j], dots[j%4]);
        }
        const float result = sum8(dots);
        if (!x) qkv[t*sqkv+vi] = result * (1.f / sqrtf(128.f));
    }
    if (!x) vc.save(hist, 128);
    #pragma unroll
    for (U j=0; j<16; ++j) matrix[8*j] = row[j];
}

// All consumers have finished with the old Q/K history and normalized
// scratch. Store the final three raw samples and reuse scratch for output.
extern "C" __global__ void delta_finish(const float *qkv, const float *z, const float *beta,
        const float *alpha, U sqkv, U sz, U sb, U sa, const float *params,
        float *state, float *out, U d, U keys, float eps, U flags, U batch) {
    const U i = threadIdx.x, heads = gridDim.x/batch;
    const U h = blockIdx.x % heads, t = blockIdx.x / heads;
    if (t >= batch-3) {
        const U qi = (h % keys)*128+i;
        float *dst = state + (h*9+(t-(batch-3)))*128+i;
        dst[0] = qkv[t*sqkv+qi];
        dst[3*128] = qkv[t*sqkv+keys*128+qi];
    }
    const float y = qkv[t*sqkv+(2*keys+h)*128+i];
    const float gate = z[t*sz+h*128+i];
    const float norm = params[4*(2*keys+heads)*128+2*heads+i];
    __shared__ double partial[4];
    const float inv = 1.f / sqrtf(float(squares(y, partial) / 128) + eps);
    out[blockIdx.x*128+i] = y*inv*norm*(flags & 2 ? silu(gate) : sigmoid(gate));
}
