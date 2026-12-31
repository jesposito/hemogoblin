// Follows ggml-cuda/fattn-common.cuh in llama.cpp (MIT, see LICENSE-ggml).
// Each half warp consumes a different row, sharing it across H queries.
#pragma once
__device__ inline float2 read_kv(const __half *p) {
    return __half22float2(*reinterpret_cast<const __half2 *>(p));
}
__device__ inline float2 read_kv(const float *p) {
    return *reinterpret_cast<const float2 *>(p);
}

template<U D, U H, class T>
__device__ __forceinline__ void grouped_part(const float *q, const T *keys, const T *values,
        float *tmp, U heads, U banks, U seen, float scale, U limit) {
    constexpr U W=D/32;
    const U part=blockIdx.x/(heads/H), h=blockIdx.x%(heads/H)*H;
    const U parts=min(limit,(seen+63)/64);
    if (part>=parts) return;
    const U i=threadIdx.x, lane=i%16, group=i/16;
    const U start=part*seen/parts, end=(part+1)*seen/parts;
    const U offset=h/(heads/banks)*D+lane*2;
    float2 x[H][W], y[H][W]={};
    float high[H],total[H]={};
    #pragma unroll
    for (U a=0;a<H;a++) {
        high[a]=-1.e30f;
        #pragma unroll
        for (U j=0;j<W;j++) x[a][j]=read_kv(q+(h+a)*D+lane*2+j*32);
    }
    #pragma unroll 1
    for (U t=start+group;t<end;t+=8) {
        const U base=t*banks*D+offset;
        float dot[H]={},f[H],p[H];
        #pragma unroll
        for (U j=0;j<W;j++) {
            const float2 k=read_kv(keys+base+j*32);
            #pragma unroll
            for (U a=0;a<H;a++) {
                dot[a]=fmaf(x[a][j].x,k.x,dot[a]);
                dot[a]=fmaf(x[a][j].y,k.y,dot[a]);
            }
        }
        #pragma unroll
        for (int d=8;d;d>>=1) {
            #pragma unroll
            for (U a=0;a<H;a++) dot[a]+=__shfl_xor_sync(0xffffu<<(i&16),dot[a],d,16);
        }
        #pragma unroll
        for (U a=0;a<H;a++) {
            const float score=scale*dot[a], next=fmaxf(high[a],score);
            f[a]=__expf(high[a]-next);
            p[a]=__expf(score-next);
            high[a]=next;
            total[a]=fmaf(total[a],f[a],p[a]);
        }
        #pragma unroll
        for (U j=0;j<W;j++) {
            const float2 v=read_kv(values+base+j*32);
            #pragma unroll
            for (U a=0;a<H;a++) {
                y[a][j].x=fmaf(p[a],v.x,f[a]*y[a][j].x);
                y[a][j].y=fmaf(p[a],v.y,f[a]*y[a][j].y);
            }
        }
    }
    __shared__ float top[H][8], sums[H][8], vectors[H][8][D];
    #pragma unroll
    for (U a=0;a<H;a++) {
        if (!lane) { top[a][group]=high[a]; sums[a][group]=total[a]; }
        #pragma unroll
        for (U j=0;j<W;j++) {
            vectors[a][group][lane*2+j*32]=y[a][j].x;
            vectors[a][group][lane*2+j*32+1]=y[a][j].y;
        }
    }
    __syncthreads();
    #pragma unroll
    for (U k=i;k<D*H;k+=128) {
        U a=k/D, c=k%D;
        float peak=top[a][0],num=0,den=0;
        #pragma unroll
        for (U j=1;j<8;j++) peak=fmaxf(peak,top[a][j]);
        #pragma unroll
        for (U j=0;j<8;j++) {
            float w=__expf(top[a][j]-peak);
            num=fmaf(w,vectors[a][j][c],num);
            den=fmaf(w,sums[a][j],den);
        }
        U slot=(h+a)*limit+part;
        tmp[slot*D+c]=num;
        if (!c) {
            tmp[heads*limit*D+slot*2]=peak;
            tmp[heads*limit*D+slot*2+1]=den;
        }
    }
}
