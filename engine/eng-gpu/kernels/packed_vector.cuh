// Shared Q4_K single-vector products. See NOTICE and LICENSE-ggml.
#pragma once
#include "weight.cuh"

struct Group { U q[8]; float d, sum; };

__device__ inline float half_round(float x) { return __half2float(__float2half(x)); }
__device__ inline U byte(int x) { return U(x) & 255; }

__device__ inline U read4(const Byte *p) {
    U u;
    memcpy(&u, p, sizeof u);
    return u;
}

// Return four packed signed codes plus the scale and bias of the group.
// Q6_K instead has two 16-element scales, no bias.
template<U kind>
__device__ __forceinline__ U codes4(const Byte *w, U group, U j, float2 &scale) {
    U g = group & 7;
    if (kind == 12 || kind == 13) {
        const Byte *p = w + (kind == 12 ? 144 : 176) * (group / 8);
        U sc = g < 4 ? p[4+g]&63 : (p[8+g]&15) | ((p[g]>>6)<<4);
        U mn = g < 4 ? p[8+g]&63 : (p[8+g]>>4) | ((p[4+g]>>6)<<4);
        scale = make_float2(fp16(p)*sc, -fp16(p+2)*mn);
        U bits = *reinterpret_cast<const U *>(p + (kind == 12 ? 16 : 48) + g/2*32 + j);
        U lo = (bits >> (4*(g%2))) & 0x0f0f0f0f;
        if (kind == 13) lo |= ((read4(p+16+j) >> g) & 0x01010101) << 4;
        return lo;
    }
    if (kind == 14) {
        const Byte *p = w + 210 * (group / 8);
        float d = fp16(p+208);
        const auto *s = reinterpret_cast<const signed char *>(p+192+g*2);
        scale = make_float2(d*s[0], d*s[1]);
        U lo = read4(p + g/4*64 + (g%2)*32 + j) >> ((g/2%2)*4);
        U hi = read4(p + 128 + g/4*32 + j) >> ((g%4)*2);
        U q = (lo & 0x0f0f0f0f) | ((hi & 0x03030303) << 4);
        return ((q | 0x80808080) - 0x20202020) ^ 0x80808080;
    }
    if (kind == 8) {
        const Byte *p = w + 34 * group;
        scale = make_float2(fp16(p),0);
        return read4(p + 2 + j);
    }
    if ((kind>=16 && kind<=18) || kind==22) {
        float d;
        U out=0;
        #pragma unroll
        for (U i=0;i<4;++i) out |= byte(low_code(w,group*32+j+i,kind,d)) << (8*i);
        low_code(w,group*32,kind,scale.x);
        low_code(w,group*32+16,kind,scale.y);
        return out;
    }
    if (kind == 21) {
        const Byte *p = w + 110 * (group / 8);
        U q = 8*g + j/4;
        U index = p[2+q] | (((p[66+g] >> (j/4)) & 1) << 8);
        U level = (p[106+g/2] >> (4*(g%2))) & 15;
        scale = make_float2(fp16(p)*(2*level+1),0);
        U signs = p[74+q/2] >> (4*(q%2));
        U bytes = iq3_grid[index], out = 0;
        #pragma unroll
        for (U t = 0; t < 4; ++t) {
            int v = byte(bytes >> (8*t));
            out |= byte((signs >> t) & 1 ? -v : v) << (8*t);
        }
        return out;
    }
    const Byte *p = w + (kind == 23 ? 136*(group/8) :
                         (kind == 6 ? 22 : 18)*group);
    float d = fp16(p);
    if (kind == 23) {
        U lo = (p[4+g/2] >> (4*(g%2))) & 15;
        U hi = (p[2+g/4] >> (2*(g%4))) & 3;
        d *= int(lo | (hi<<4)) - 32;
    }
    scale = make_float2(d,0);
    U bits = read4(p + (kind == 23 ? 8+16*g : kind == 6 ? 6 : 2) + j%16);
    U codes = (bits >> (4*(j/16))) & 0x0f0f0f0f;
    U out = 0;
    #pragma unroll
    for (U t = 0; t < 4; ++t) {
        int v = byte(codes >> (8*t));
        if (kind == 6) v |= ((p[2+j/8] >> (j%8+t))&1) << 4;
        out |= byte(kind == 20 || kind == 23 ? iq4_levels[v] : v - (kind == 6 ? 16 : 8)) << (8*t);
    }
    return out;
}

template<U kind>
__device__ __forceinline__ float group_dot(const Byte *w, U group, const Group &x) {
    int low=0, high=0;
    float2 a;
    #pragma unroll
    for (U j=0;j<8;++j) {
        int q = int(codes4<kind>(w,group,j*4,a));
        if (j<4) low = __dp4a(q,int(x.q[j]),low);
        else high = __dp4a(q,int(x.q[j]),high);
    }
    float val = (kind==14 || kind==17 || kind==22) ? a.x*low+a.y*high : a.x*(low+high);
    return val*x.d + (kind==12 || kind==13 ? a.y*x.sum : 0);
}

__device__ __forceinline__ float finish_vector(float acc) {
    #pragma unroll
    for (int d=16;d;d/=2) acc += __shfl_down_sync(mask,acc,d);
    return acc;
}

template<U kind>
__device__ __forceinline__ float warp_vector(const Byte *w, const Group *x, U r, U k) {
    float acc = 0;
    #pragma unroll 1
    for (U z=threadIdx.x%32; z<k/32; z+=32)
        acc += group_dot<kind>(w,r*(k/32)+z,x[z]);
    return finish_vector(acc);
}
