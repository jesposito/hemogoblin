// Adapted from llama.cpp ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q4_k.comp.
// Copyright (c) 2023-2026 The ggml authors, MIT, see LICENSE-ggml.
__device__ __forceinline__ float vdot(float4 x,U q) {
    return __fmaf_rn(x.x,float(q&15),__fmaf_rn(x.y,float((q>>8)&15),
           __fmaf_rn(x.z,float((q>>16)&15),x.w*float((q>>24)&15))));
}

__device__ __forceinline__ float q4_part(const Byte *w,const float4 *x,U lane,float sum) {
    const U high=(lane>>3)&1, j=lane&7;
    const U shift=high*2;
    const U lo=*reinterpret_cast<const unsigned short *>(w+4+shift);
    const U mn=*reinterpret_cast<const unsigned short *>(w+8+shift);
    const U hi=*reinterpret_cast<const unsigned short *>(w+12+shift);
    const U v=lo|(mn<<16);
    const U t=(hi&0x0f0f)|((hi&0xf0f0)<<12)|((v&0xc0c0c0c0)>>2);
    const float scale=fp16(w), bias=fp16(w+2);
    const U *packed=reinterpret_cast<const U*>(w+16)+high*8+j;
    const U a=packed[0], b=packed[16];
    const U q[4]={a,a>>4,b,b>>4};
    const float s[4]={float(v&63),float((v>>8)&63),float(t&63),float((t>>8)&63)};
    const float m[4]={float((v>>16)&63),float((v>>24)&63),float((t>>16)&63),float(t>>24)};
    const float4 *z=x+16*high+j;
    const float4 h[4]={z[0],z[8],z[32],z[40]};
    float dotq=vdot(h[3],q[3])*s[3];
    #pragma unroll
    for(int i=2;i>=0;--i) dotq=__fmaf_rn(vdot(h[i],q[i]),s[i],dotq);
    float zmin=0;
    #pragma unroll
    for(int k=3;k>=0;--k) {
        #pragma unroll
        for(int i=3;i>=0;--i) {
            const float r=k==0?h[i].x:k==1?h[i].y:k==2?h[i].z:h[i].w;
            zmin=__fmaf_rn(r,m[i],zmin);
        }
    }
    return __fmaf_rn(scale,dotq,__fmaf_rn(-bias,zmin,sum));
}

// Some GGML blocks have only two-byte alignment even at an aligned base.
__device__ __forceinline__ U read_codes(const Byte *p) {
    const auto *h = reinterpret_cast<const unsigned short *>(p);
    return U(h[0]) | (U(h[1]) << 16);
}

template<U K>
__device__ __forceinline__ float group_dot(const Byte *p, U g, U j, float4 x) {
    U q=0, signs=0;
    float d=1;
    if (K==8) {
        const Byte *b=p+34*g;
        d=fp16(b);
        q=read_codes(b+2+4*j);
    } else if (K==14) {
        const U l=read_codes(p+(g/4)*64+(g%2)*32+4*j);
        const U h=read_codes(p+128+(g/4)*32+4*j);
        q=((l>>((g/2%2)*4)) & 0x0f0f0f0fu) | (((h>>((g%4)*2)) & 0x03030303u)<<4);
        d=fp16(p+208)*float(static_cast<signed char>(p[192+2*g+j/4]));
    } else if (K==21) {
        const U index=p[2+8*g+j] | (((p[66+g]>>j)&1)<<8);
        q=iq3_grid[index];
        signs=p[74+4*g+j/2] >> ((j%2)*4);
        d=fp16(p)*float(2*((p[106+g/2]>>((g%2)*4))&15)+1);
    } else if (K==23) {
        const U lo=(p[4+g/2]>>((g%2)*4))&15, hi=(p[2+g/4]>>((g%4)*2))&3;
        d=fp16(p)*float(int(lo|(hi<<4))-32);
        q=read_codes(p+8+16*g+4*(j%4))>>((j/4)*4);
    } else if (K==2 || K==6) {
        const Byte *b=p+(K==2?18:22)*g;
        d=fp16(b);
        q=(read_codes(b+(K==2?2:6)+4*(j%4))>>((j/4)*4))&0x0f0f0f0fu;
        if (K==6) {
            const U h=b[2+j/2]>>((j%2)*4);
            #pragma unroll
            for (int a=0;a<4;++a) q|=((h>>a)&1)<<(8*a+4);
        }
    } else if (K==13) {
        const U s=g<4?p[4+g]&63:(p[8+g]&15)|((p[g]>>6)<<4);
        const U m=g<4?p[8+g]&63:(p[8+g]>>4)|((p[g+4]>>6)<<4);
        const U lo=read_codes(p+48+32*(g/2)+4*j)>>((g%2)*4);
        const U hi=read_codes(p+16+4*j)>>g;
        q=(lo&0x0f0f0f0fu)|((hi&0x01010101u)<<4);
        float t=0;
        #pragma unroll
        for(int a=0;a<4;++a)
            t=__fmaf_rn((&x.x)[a],float((q>>(8*a))&31),t);
        return __fmaf_rn(fp16(p)*s,t,-fp16(p+2)*m*((x.x+x.y)+(x.z+x.w)));
    } else if (K==30) {
        float t=0;
        #pragma unroll
        for(int a=0;a<4;++a) {
            U b=reinterpret_cast<const unsigned short*>(p)[32*g+4*j+a];
            t=__fmaf_rn((&x.x)[a],__uint_as_float(b<<16),t);
        }
        return t;
    } else {
        const U index=4*g+j/2;
        U scale;
        if (K==16 || K==18) {
            const U bits=read_codes(p+(K==16?6+8*g:66+4*g));
            scale=bits>>28;
            signs=(bits>>(7*(index%4)))&127;
            if (K==16) q=U(IQ2XXS[p[2+8*g+index%4]]>>((j%2)*32));
            else q=IQ3XXS[p[2+8*g+j]];
        } else {
            scale=(p[(K==17?66:74)+g]>>((j/4)*4))&15;
            if (K==17) {
                const U code=reinterpret_cast<const unsigned short*>(p+2)[index];
                q=U(IQ2XS[code&511]>>((j%2)*32));
                signs=code>>9;
            } else {
                const U high=(p[66+g]>>(2*(index%4)))&3;
                q=U(IQ2S[p[2+index]+256*high]>>((j%2)*32));
                signs=p[34+index];
            }
        }
        if (K!=22) signs|=(__popc(signs)&1)<<7;
        signs>>=(j%2)*4;
        d=fp16(p)*(K==18?0.25f:0.125f)*float(2*scale+1);
    }
    float sum=0;
    #pragma unroll
    for (int a=0;a<4;++a) {
        int v=int((q>>(8*a))&255);
        if (K==8) v=static_cast<signed char>(v);
        else if (K==23) v=iq4_levels[v&15];
        else if (K==14 || K==2 || K==6) v-=K==14?32:K==2?8:16;
        else if ((signs>>a)&1) v=-v;
        sum=__fmaf_rn((&x.x)[a],float(v),sum);
    }
    return d*sum;
}

// Each half warp covers 256 inputs in four groups of 16 float4 loads.
template<U K, U Bytes>
__device__ __forceinline__ float grouped_vector(const Byte *base, U at, const float4 *x, U k) {
    const U lane=threadIdx.x%32;
    float total=0;
    for(U i=lane/16;i<k/256;i+=2) {
        const Byte *b=base+(at/256+i)*static_cast<unsigned long long>(Bytes);
        #pragma unroll
        for(U n=0;n<4;++n) {
            const U g=2*n+(lane/8)%2, j=lane%8;
            total+=group_dot<K>(b,g,j,x[i*64+8*g+j]);
        }
    }
    #pragma unroll
    for(int shift=16;shift;shift>>=1) total+=__shfl_down_sync(mask,total,shift);
    return total;
}

// Two 16-lane groups per warp. Each lane loads four vectors and factors
// out the four scales and minima. Odd numbers of superblocks are valid.
__device__ __forceinline__ float vector_dot(const void *w, U at, const float *x,U k,U kind) {
#ifndef HEMO_REFERENCE_DOT
    if (kind==12 && k%256==0 && (reinterpret_cast<unsigned long long>(x)&15)==0 &&
        (reinterpret_cast<unsigned long long>(w)&3)==0) {
        const Byte *p=static_cast<const Byte*>(w)+(at/256)*144ull;
        U lane=threadIdx.x%32;
        float total=0;
        #pragma unroll 2
        for(U i=lane/16;i<k/256;i+=2)
            total=q4_part(p+i*144ull,reinterpret_cast<const float4*>(x)+64*i,lane,total);
        #pragma unroll
        for(int shift=16;shift;shift>>=1) total+=__shfl_down_sync(mask,total,shift);
        return total;
    }
    if (k%256==0 && !(reinterpret_cast<unsigned long long>(x)&15)) {
        const auto *base=static_cast<const Byte*>(w);
        const auto *v=reinterpret_cast<const float4*>(x);
        switch (kind) {
            case 8: return grouped_vector<8,272>(base,at,v,k);
            case 14: return grouped_vector<14,210>(base,at,v,k);
            case 21: return grouped_vector<21,110>(base,at,v,k);
            case 23: return grouped_vector<23,136>(base,at,v,k);
            case 13: return grouped_vector<13,176>(base,at,v,k);
            case 30: return grouped_vector<30,512>(base,at,v,k);
            case 2: return grouped_vector<2,144>(base,at,v,k);
            case 6: return grouped_vector<6,176>(base,at,v,k);
            case 16: return grouped_vector<16,66>(base,at,v,k);
            case 17: return grouped_vector<17,74>(base,at,v,k);
            case 18: return grouped_vector<18,98>(base,at,v,k);
            case 22: return grouped_vector<22,82>(base,at,v,k);
        }
    }
#endif
    return dot(w,at,x,k,kind);
}
