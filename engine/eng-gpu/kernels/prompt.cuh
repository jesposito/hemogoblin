// Decode four adjacent weights per thread before the shared transpose.
// Inputs here are four-aligned and kind 12 has a word-aligned base.
template<U K>
__device__ __forceinline__ float4 prompt_four(const Byte *w,U at) {
    const U g=(at/32)%8, j=(at/4)%8;
    float4 out;
    U q=0, signs=0;
    float d=0, bias=0;
    if (K==12) {
        const Byte *p=w+(at/256)*144ull;
        const U sc=g<4?p[4+g]&63:(p[8+g]&15)|((p[g]>>6)<<4);
        const U mn=g<4?p[8+g]&63:(p[8+g]>>4)|((p[4+g]>>6)<<4);
        q=(*reinterpret_cast<const U*>(p+16+32*(g/2)+4*j))>>((g%2)*4);
        d=fp16(p)*float(sc);
        bias=fp16(p+2)*float(mn);
    } else if (K==14) {
        const Byte *p=w+(at/256)*210ull;
        const U lo=read_codes(p+(g/4)*64+(g%2)*32+4*j);
        const U hi=read_codes(p+128+(g/4)*32+4*j);
        q=((lo>>((g/2%2)*4)) & 0x0f0f0f0fu) | (((hi>>((g%4)*2)) & 0x03030303u)<<4);
        d=fp16(p+208)*float(static_cast<signed char>(p[192+2*g+j/4]));
    } else if (K==18) {
        const Byte *p=w+(at/256)*98ull;
        const U bits=read_codes(p+66+4*g);
        q=IQ3XXS[p[2+8*g+j]];
        signs=(bits>>(7*(j/2)))&127;
        signs|=(__popc(signs)&1)<<7;
        signs>>=(j%2)*4;
        d=fp16(p)*0.25f*float(2*(bits>>28)+1);
    } else if (K==21) {
        const Byte *p=w+(at/256)*110ull;
        q=iq3_grid[p[2+8*g+j] | (((p[66+g]>>j)&1)<<8)];
        signs=p[74+4*g+j/2] >> ((j%2)*4);
        d=fp16(p)*float(2*((p[106+g/2]>>((g%2)*4))&15)+1);
    } else if (K==23) {
        const Byte *p=w+(at/256)*136ull;
        const U lo=(p[4+g/2]>>((g%2)*4))&15, hi=(p[2+g/4]>>((g%4)*2))&3;
        d=fp16(p)*float(int(lo|(hi<<4))-32);
        q=read_codes(p+8+16*g+4*(j%4))>>((j/4)*4);
    }
    #pragma unroll
    for (U a=0;a<4;++a) {
        int v=int((q>>(8*a))&255);
        if (K==12) v&=15;
        else if (K==23) v=iq4_levels[v&15];
        else if (K==14) v-=32;
        else if ((signs>>a)&1) v=-v;
        (&out.x)[a]=K==12?d*float(v)-bias:d*float(v);
    }
    return out;
}

// A block covers 64 tokens and 128 rows. Stage 32 columns at a
// time, transposing the two tiles in shared memory. XOR the vector
// index into the row so the transpose stores hit distinct banks.
// Each thread accumulates 8 x 8 outputs in increasing column order.
template<U K>
__device__ __forceinline__ void prompt_dot(const Byte *__restrict__ w,
        const float *__restrict__ x, float *__restrict__ y, U rows, U k,
        float4 a[32][32], float4 b[32][16]) {
    const U t=threadIdx.x, m=t%16, n=t/16;
    const U first=(blockIdx.x/(rows/128))*64;
    const U row=(blockIdx.x%(rows/128))*128;
    const U col=t%8, r=t/8, bank=r^(col*4);
    float acc[8][8]={};
    #pragma unroll 1
    for (U base=0;base<k;base+=32) {
        const U j=base+col*4;
        #pragma unroll
        for (U h=0;h<4;++h) {
            float4 v=*reinterpret_cast<const float4*>(x+(first+r+h*16)*k+j);
            #pragma unroll
            for (U l=0;l<4;++l)
                reinterpret_cast<float*>(b[col*4+l])[bank^(h*16)]=(&v.x)[l];
        }
        #pragma unroll 4
        for (U h=0;h<8;++h) {
            float4 v=prompt_four<K>(w,(row+r+h*16)*k+j);
            #pragma unroll
            for (U l=0;l<4;++l)
                reinterpret_cast<float*>(a[col*4+l])[bank^(h*16)]=(&v.x)[l];
        }
        __syncthreads();
        #pragma unroll
        for (U z=0;z<32;++z) {
            const U shift=z/4;
            float4 av[2]={a[z][m^shift], a[z][(m+16)^shift]};
            float4 bv[2]={b[z][n^shift], b[z][(n+8)^shift]};
            #pragma unroll
            for (U u=0;u<8;++u) {
                #pragma unroll
                for (U v=0;v<8;++v)
                    acc[u][v]=__fmaf_rn(reinterpret_cast<float*>(bv)[u],reinterpret_cast<float*>(av)[v],acc[u][v]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (U u=0;u<8;++u) {
        #pragma unroll
        for (U v=0;v<8;++v)
            y[(first+n*4+(u/4)*32+u%4)*rows+row+m*4+(v/4)*64+v%4]=acc[u][v];
    }
}


// Full panels only. Keep the packed kind outside the reduction loop.
extern "C" __global__ __launch_bounds__(128,3) void prompt_tiles(
        const Byte *w, const float *x, float *y, U rows, U k, U batch, U kind) {
    __shared__ float4 a[32][32], b[32][16];
    if (blockIdx.x >= rows/128*(batch/64)) return;
    switch (kind) {
        case 12: return prompt_dot<12>(w,x,y,rows,k,a,b);
        case 14: return prompt_dot<14>(w,x,y,rows,k,a,b);
        case 18: return prompt_dot<18>(w,x,y,rows,k,a,b);
        case 21: return prompt_dot<21>(w,x,y,rows,k,a,b);
        case 23: return prompt_dot<23>(w,x,y,rows,k,a,b);
    }
}
