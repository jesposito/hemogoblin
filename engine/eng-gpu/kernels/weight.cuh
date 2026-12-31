#pragma once
#include <cuda_fp16.h>

using U = unsigned;
using Byte = unsigned char;
constexpr U mask = 0xffffffffu;

__device__ inline U index1() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ inline float fp16(const Byte *p) {
    return __half2float(*reinterpret_cast<const __half *>(p));
}

// GGML codebooks from ggml-common.h at 4066b9d via eng-quant/iq.blood.
// Copyright (c) 2023-2026 The ggml authors. See LICENSE-ggml.
static __device__ const U iq3_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};
static __device__ const signed char iq4_levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static __device__ const signed char fp4_levels[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// IQ2_XXS, IQ2_XS, IQ3_XXS and IQ2_S. Every grid selects eight
// magnitudes, or two groups of four for IQ3_XXS.
#include "grids.cuh"
__device__ inline int low_code(const Byte *w, U i, U kind, float &d) {
    U stride = kind == 16 ? 66 : kind == 17 ? 74 : kind == 18 ? 98 : 82;
    const Byte *p = w + stride * (i/256);
    U j = i/8 % 32, g = j/4, mag, signs, scale;
    if (kind == 16 || kind == 18) {
        U start = 2+g*8;
        U offset = kind == 16 ? start+4 : 66+4*g;
        U word;
        memcpy(&word, p+offset, sizeof word);
        signs = (word >> (7*(j%4))) & 127;
        scale = word >> 28;
        if (kind == 16) mag = (IQ2XXS[p[start+j%4]] >> (8*(i%8))) & 255;
        else mag = (IQ3XXS[p[2+i/4%64]] >> (8*(i%4))) & 255;
    } else {
        scale = (p[stride-8+g] >> (4*(j/2%2))) & 15;
        if (kind == 17) {
            U code = p[2+j*2] | (U(p[3+j*2])<<8);
            signs = code >> 9;
            mag = (IQ2XS[code&511] >> (8*(i%8))) & 255;
        } else {
            U high = (p[66+g] >> (2*(j%4))) & 3;
            signs = p[34+j];
            mag = (IQ2S[p[2+j]+256*high] >> (8*(i%8))) & 255;
        }
    }
    if (kind != 22) signs |= (__popc(signs)&1) << 7;
    d = fp16(p) * (kind == 18 ? 0.25f : 0.125f) * (2*scale+1);
    return (signs>>(i%8))&1 ? -int(mag) : int(mag);
}

// GGML type numbers. Each lane reads the same 32-value group as its peers.
// Indices are in elements, regardless of the tensor's storage format.
__device__ __forceinline__ float weight(const void *w, U i, U kind) {
    const Byte *p = static_cast<const Byte *>(w);
    U j = i % 32;
    if (kind == 0) return static_cast<const float *>(w)[i];
    if (kind == 1) return fp16(p + 2ull * i);
    if (kind == 30) { // BF16, including subnormals and signed zero
        U bits = static_cast<const unsigned short *>(w)[i];
        return __uint_as_float(bits << 16);
    }
    if ((kind >= 16 && kind <= 18) || kind == 22) {
        float scale;
        int code = low_code(p, i, kind, scale);
        return scale * float(code);
    }
    if (kind == 20 || kind == 23) { // IQ4_NL and IQ4_XS
        U group = kind == 20 ? 0 : (i / 32) % 8;
        p += kind == 20 ? (i / 32) * 18 : (i / 256) * 136;
        float scale = fp16(p);
        if (kind == 23) {
            U lo = (p[4 + group / 2] >> (4 * (group % 2))) & 15;
            U hi = (p[2 + group / 4] >> (2 * (group % 4))) & 3;
            scale *= float(int(lo | (hi << 4)) - 32);
        }
        U start = kind == 20 ? 2 : 8 + 16 * group;
        U code = (p[start + j % 16] >> (4 * (j / 16))) & 15;
        return scale * float(iq4_levels[code]);
    }
    if (kind == 40) { // NVFP4: a one-byte float scales each 16 of the 64 values
        p += 36 * (i / 64);
        U v = p[i % 64 / 16], s = v & 127, code = (p[4 + i % 64 / 16 * 8 + i % 8] >> (4 * (i % 16 / 8))) & 15;
        // The scale holds half the weight, because the levels are doubled to be whole numbers.
        float scale = v == 127 ? 0.0f : s < 8 ? float(s) / 1024.0f : __uint_as_float((s + 952) << 20);
        return scale * float(fp4_levels[code]);
    }
    if (kind == 21) { // IQ3_S, a nine-bit grid index per four values
        p += (i / 256) * 110;
        U group = (i / 32) % 8, q = (i / 4) % 64;
        U index = p[2 + q] | (((p[66 + group] >> (q % 8)) & 1) << 8);
        U mag = (iq3_grid[index] >> (8 * (i % 4))) & 255;
        bool neg = (p[74 + (i / 8) % 32] >> (i % 8)) & 1;
        U scale = (p[106 + group / 2] >> (4 * (group % 2))) & 15;
        return fp16(p) * float(2 * scale + 1) * (neg ? -float(mag) : float(mag));
    }
    if (kind == 8) { // Q8_0
        p += 34 * (i / 32);
        return fp16(p) * float(static_cast<signed char>(p[2 + j]));
    }
    // Some legacy files mix centred (_0) and affine (_1) blocks.
    if (kind == 2 || kind == 3 || kind == 6 || kind == 7) {
        bool five = kind >= 6, affine = kind & 1;
        U high = affine ? 4 : 2;
        U low = high + (five ? 4 : 0);
        p += (low + 16) * (i / 32);
        int code = (p[low + j % 16] >> (4 * (j / 16))) & 15;
        if (five) code |= ((p[high + j / 8] >> (j % 8)) & 1) << 4;
        if (affine) return fp16(p) * float(code) + fp16(p + 2);
        return fp16(p) * float(code - (five ? 16 : 8));
    }
    U g = (i / 32) % 8;
    if (kind == 10 || kind == 11) {
        // Two-bit planes in groups of 32. One scale applies to 16 codes.
        U unit = 2 * g + j / 16;
        p += (i / 256) * (kind == 10 ? 84ull : 110ull);
        U q = p[(kind == 10 ? 16 : 32) + g / 4 * 32 + j];
        int code = (q >> (2 * (g % 4))) & 3;
        if (kind == 10) {
            U scales = p[unit];
            return fp16(p + 80) * float(scales & 15) * float(code)
                 - fp16(p + 82) * float(scales >> 4);
        }
        U lo = (p[96 + unit % 8] >> (4 * (unit / 8))) & 15;
        U hi = (p[104 + unit % 4] >> (2 * (unit / 4))) & 3;
        int scale = int(lo | (hi << 4)) - 32;
        if (!(p[j] & (1u << g))) code -= 4;
        return fp16(p + 108) * float(scale) * float(code);
    }
    if (kind == 14) { // Q6_K: four planes in each half of the superblock.
        p += 210 * (i / 256);
        int lo = (p[g / 4 * 64 + g % 2 * 32 + j] >> ((g / 2 % 2) * 4)) & 15;
        int hi = (p[128 + g / 4 * 32 + j] >> ((g % 4) * 2)) & 3;
        int scale = static_cast<signed char>(p[192 + g * 2 + j / 16]);
        return fp16(p + 208) * float(scale) * float((lo | (hi << 4)) - 32);
    }
    // Q4_K and Q5_K have 8 six-bit scales and minima packed into 12 bytes.
    bool five = kind == 13;
    p += (five ? 176 : 144) * (i / 256);
    U sc = g < 4 ? p[4 + g] & 63 : (p[8 + g] & 15) | ((p[g] >> 6) << 4);
    U mn = g < 4 ? p[8 + g] & 63 : (p[8 + g] >> 4) | ((p[4 + g] >> 6) << 4);
    U code = (p[(five ? 48 : 16) + g / 2 * 32 + j] >> (4 * (g % 2))) & 15;
    if (five) code |= ((p[16 + j] >> g) & 1) << 4;
    return fp16(p) * float(sc) * float(code) - fp16(p + 2) * float(mn);
}

// Preserve forward.dot's four eight-lane accumulators and final left fold.
__device__ inline float finish_dot(float s) {
    s += __shfl_down_sync(mask, s, 8);
    s += __shfl_down_sync(mask, s, 16);
    float total = s;
    #pragma unroll
    for (U j = 1; j < 8; ++j) total += __shfl_sync(mask, s, j);
    return total;
}

// Process a whole superblock per warp. The layout and offsets inside the
// eight groups are constants, so adjacent groups can share loads. Keep the
// eight FMAs in forward.dot's order even though the codes load in parallel.
template<U kind>
__host__ __device__ constexpr U warp_bytes() {
    return kind == 8 ? 272 : kind == 12 ? 144 : kind == 14 ? 210 :
           kind == 17 ? 74 : kind == 18 ? 98 : kind == 21 ? 110 :
           kind == 22 ? 82 : kind == 23 ? 136 : kind == 30 ? 512 : kind == 40 ? 144 : 0;
}

template<U kind>
__device__ __forceinline__ float kdot(const Byte *p, const float *x, U k, U lane) {
    constexpr U stride = warp_bytes<kind>();
    static_assert(stride != 0, "unsupported unrolled dot format");
    float s = 0;
    #pragma unroll 1
    for (U b = 0; b < k; b += 256, p += stride) {
        #pragma unroll
        for (U g = 0; g < 8; ++g)
            s = __fmaf_rn(weight(p, g * 32 + lane, kind), x[b + g * 32 + lane], s);
    }
    return s;
}

__device__ __forceinline__ float dot(const void *w, U at, const float *x, U k, U kind) {
    U lane = threadIdx.x % 32;
    const auto *p = static_cast<const Byte *>(w);
    // at is in elements, including for BF16 and Q8_0. Multiply in
    // 64 bits before dividing so a large bank cannot wrap the byte offset.
    if (k % 256 == 0) {
        #define WARP_CASE(K) case K: return finish_dot(kdot<K>(p + 1ull * at * warp_bytes<K>() / 256, x, k, lane))
        switch (kind) {
            WARP_CASE(8);
            WARP_CASE(12);
            WARP_CASE(14);
            WARP_CASE(17);
            WARP_CASE(18);
            WARP_CASE(21);
            WARP_CASE(22);
            WARP_CASE(23);
            WARP_CASE(30);
            WARP_CASE(40);
        }
        #undef WARP_CASE
    }
    U stop = k & ~31u;
    float s = 0;
    #pragma unroll 1
    for (U j = lane; j < stop; j += 32)
        s = __fmaf_rn(weight(w, at + j, kind), x[j], s);
    // Only dense tensors can have a partial warp at the end of a row.
    if (lane < 8)
        for (U j = stop + lane; j < (k & ~7u); j += 8)
            s = __fmaf_rn(weight(w, at + j, kind == 30 ? 30 : kind == 1), x[j], s);
    float total = finish_dot(s);
    if (lane == 0)
        for (U j = k & ~7u; j < k; ++j)
            total += weight(w, at + j, kind == 30 ? 30 : kind == 1) * x[j];
    return total;
}

