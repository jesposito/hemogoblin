#pragma once

// BF16, ties to even.
static __device__ __forceinline__ unsigned short to_bf16(float x) {
    const unsigned bits = __float_as_uint(x);
    if (!isfinite(x)) return (unsigned short) ((bits >> 16) | ((bits & 0xffffu) ? 1u : 0u));
    return (unsigned short) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
