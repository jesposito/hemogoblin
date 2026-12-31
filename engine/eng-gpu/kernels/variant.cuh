// Split attention variants use a second angle table only on local layers.
// Before softmax discard keys outside each query's window, including when
// a single prompt straddles the window boundary.
extern "C" __global__ void mask_window(float *scores, U heads, U seen,
                                        U batch, U window, const U *cursor) {
    if (cursor) seen = cursor[0] + 1;
    U i = index1();
    if (i >= batch * heads * seen) return;
    U last = seen - batch + (i / seen) / heads;
    if (i % seen + window <= last) scores[i] = -__int_as_float(0x7f800000);
}

extern "C" __global__ void scale_values(float *x, U n, float scale) {
    U i = index1();
    if (i < n) x[i] *= scale;
}

extern "C" __global__ void cap_logits(float *x, U n, float cap) {
    U i = index1();
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// Match the CPU table, rounding both the input and the GELU value to half.
extern "C" __global__ void gelu_gate(float *g, const float *up, U n) {
    U i = index1();
    if (i >= n) return;
    float x = g[i];
    if (x <= -10.f) x = 0;
    else if (x < 10.f) {
        float h = __half2float(__float2half_rn(x));
        float z = 0.7978845608028654f * h * (1.f + 0.044715f * h * h);
        x = __half2float(__float2half_rn(0.5f * h * (1.f + tanhf(z))));
    }
    g[i] = x * up[i];
}
