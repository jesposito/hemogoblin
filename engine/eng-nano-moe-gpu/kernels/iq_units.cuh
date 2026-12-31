// Decoders for the superblock kernels: the 32 weights of one unit of a 256-weight block, as
// weight() in weight.cuh gives them, with the block's shared fields read once.
#pragma once
#include "weight.cuh"

// IQ3_XXS: a 16-bit scale, 64 grid bytes of four magnitudes each, then for each unit a word of
// four 7-bit sign groups and a 4-bit scale.
struct Iq3xxs {
    static constexpr U span = 256;
    static constexpr U bytes = 98;
    static __device__ __forceinline__ void decode32(const Byte *item, U unit, float v[32]) {
        U word;
        memcpy(&word, item + 66 + 4 * unit, sizeof word);
        const float d = fp16(item) * 0.25f * (2 * (word >> 28) + 1);
        #pragma unroll
        for (U s = 0; s < 4; ++s) {
            U signs = (word >> (7 * s)) & 127;
            signs |= (__popc(signs) & 1) << 7;
            #pragma unroll
            for (U b = 0; b < 2; ++b) {
                const U grid = IQ3XXS[item[2 + 8 * unit + 2 * s + b]];
                #pragma unroll
                for (U m = 0; m < 4; ++m) {
                    const int mag = int((grid >> (8 * m)) & 255);
                    v[8 * s + 4 * b + m] = d * float((signs >> (4 * b + m)) & 1 ? -mag : mag);
                }
            }
        }
    }
};

// IQ2_S: a 16-bit scale, 32 grid low bytes, 32 sign bytes, 8 bytes of grid high bits and 8 of
// 4-bit scales, one scale for each 16 weights.
struct Iq2s {
    static constexpr U span = 256;
    static constexpr U bytes = 82;
    static __device__ __forceinline__ void decode32(const Byte *item, U unit, float v[32]) {
        #pragma unroll
        for (U jj = 0; jj < 4; ++jj) {
            const U j = 4 * unit + jj;
            const unsigned long long grid = IQ2S[item[2 + j] + 256 * ((item[66 + unit] >> (2 * jj)) & 3)];
            const U signs = item[34 + j];
            const float d = fp16(item) * 0.125f * (2 * ((item[74 + unit] >> (4 * (jj / 2))) & 15) + 1);
            #pragma unroll
            for (U m = 0; m < 8; ++m) {
                const int mag = int(U(grid >> (8 * m)) & 255);
                v[8 * jj + m] = d * float((signs >> m) & 1 ? -mag : mag);
            }
        }
    }
};
