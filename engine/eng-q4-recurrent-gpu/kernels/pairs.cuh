// Products of numbers kept as a BF16 value and its BF16 rounding rest, for 16 by 8 tiles.
// Adapted from llama.cpp 4066b9d ggml/src/ggml-cuda/mma.cuh. MIT, see LICENSE-ggml.
#pragma once
#include <cuda_bf16.h>
#include "common.cuh"

template<int R, int C> struct alignas(16) Tile {
    nv_bfloat16 hi[R*C], lo[R*C];
    __device__ static int at(int r, int c) {
        return r*C + (c ^ ((r*8) & (C-1) & 63));
    }
    __device__ void put(int r, int c, float a, float b) {
        const int i = at(r,c);
        const nv_bfloat162 h = __float22bfloat162_rn(make_float2(a,b));
        const float2 f = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi+i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo+i) = __float22bfloat162_rn(make_float2(a-f.x,b-f.y));
    }
    __device__ const nv_bfloat16 *ptr(int r, int c, bool residual) const {
        return (residual ? lo : hi) + at(r,c);
    }
};

struct Acc {
    float f[4];
    __device__ void add(uint4 a, uint2 b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(f[0]),"+f"(f[1]),"+f"(f[2]),"+f"(f[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
    }
    template<int R,int C> __device__ void store(Tile<R,C> &a, int r, int c) const {
        a.put(r,c,f[0],f[1]);
        a.put(r+8,c,f[2],f[3]);
    }
};

template<bool trans,int R,int C> __device__ uint4 left(const Tile<R,C>& a, int r, int k, bool residual) {
    const int i = threadIdx.x%16, j = (threadIdx.x/16%2)*8;
    U addr = __cvta_generic_to_shared(a.ptr((trans?k:r)+i,(trans?r:k)+j,residual));
    uint4 v;
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(v.x),"=r"(v.z),"=r"(v.y),"=r"(v.w) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr) : "memory");
    }
    return v;
}

template<bool trans,int R,int C> __device__ uint2 right(const Tile<R,C>& b, int c, int k, bool residual) {
    const int l = threadIdx.x%16;
    U addr = __cvta_generic_to_shared(b.ptr(trans?k+l:c+l%8,trans?c:k+l/8*8,residual));
    uint2 v;
    if (trans) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
            : "=r"(v.x),"=r"(v.y) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
            : "=r"(v.x),"=r"(v.y) : "r"(addr) : "memory");
    }
    return v;
}

// `rest` adds the product of the two rests, the smallest of the four parts.
template<int K,bool TA=false,bool TB=true,bool rest=false,typename A,typename B>
__device__ __forceinline__ void product(Acc& dst,const A& a,const B& b,int r,int c) {
    #pragma unroll
    for (int k=0;k<K;k+=16) {
        auto ah=left<TA>(a,r,k,false), al=left<TA>(a,r,k,true);
        auto bh=right<TB>(b,c,k,false), bl=right<TB>(b,c,k,true);
        if constexpr (rest) dst.add(al,bl);
        dst.add(al,bh);
        dst.add(ah,bl);
        dst.add(ah,bh);
    }
}
