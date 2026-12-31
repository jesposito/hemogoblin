#pragma once
// Adapted from exllamav3 (https://github.com/turboderp-org/exllamav3),
// exllamav3_ext/hgemm_f16acc.cu at a7c9ade, MIT. See NOTICE and LICENSE-exllamav3.
// Here X is F32 [tokens,K] and W is GGUF [rows,K], so both shared panels
// have K contiguous. One block owns 64 tokens x 128 outputs. The two
// stages together need 30 KiB, within the default shared memory limit.
namespace dense16 {
__device__ __forceinline__ U smem_u32(const void *p) {
    return static_cast<U>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix_x4(U *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_f16(U *c, const U *a, const U *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void convert4(half *dst, const float *src) {
    const float4 v = *reinterpret_cast<const float4 *>(src);
    half2 *p = reinterpret_cast<half2 *>(dst);
    p[0] = __floats2half2_rn(v.x,v.y);
    p[1] = __floats2half2_rn(v.z,v.w);
}

constexpr U pitch = 40;
template<U rows> struct __align__(16) Panel {
    half a[64][pitch], b[rows][pitch];
};

template<bool packed, U rows>
__device__ __forceinline__ void stage(Panel<rows> &p, const Byte *w, const float *x, U k, U pos) {
    const U tid = threadIdx.x;
    if (packed) {
        #pragma unroll
        for (U i=tid; i<rows*4; i+=128) {
            const U r=i/4, col=(i%4)*8;
            const half *src = reinterpret_cast<const half *>(w)+r*k+pos+col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                          :: "r"(smem_u32(&p.b[r][col])), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
        #pragma unroll
        for (U i=tid; i<rows*8; i+=128) {
            const U r=i/8, col=(i%8)*4;
            convert4(&p.b[r][col],reinterpret_cast<const float *>(w)+r*k+pos+col);
        }
    }
    #pragma unroll
    for (U i=tid; i<64*8; i+=128) {
        const U r=i/8, col=(i%8)*4;
        convert4(&p.a[r][col],x+r*k+pos+col);
    }
}

template<bool packed>
__device__ __forceinline__ void product(const Byte *w, const float *x, float *y, U rows, U k, Panel<128> *p) {
    const U bm = blockIdx.x/(rows/128)*64, bn = blockIdx.x%(rows/128)*128;
    const U warp = threadIdx.x/32, lane = threadIdx.x%32;
    const U wm = (warp/2)*32, wn = (warp%2)*64;
    x += bm*k;
    w += static_cast<unsigned long long>(bn)*k*(packed?2:4);
    float acc[2][8][4] = {};
    stage<packed>(p[0],w,x,k,0);
    for (U pos=0; pos<k; pos+=32) {
        const U slot=(pos/32)%2;
        if (packed) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (pos+32<k) stage<packed>(p[slot^1],w,x,k,pos+32);
        U a[2][2][4], b[2][4][4];
        #pragma unroll
        for (U h=0; h<2; ++h) {
            #pragma unroll
            for (U i=0; i<2; ++i)
                ldmatrix_x4(a[h][i],&p[slot].a[wm+16*i+lane%16][16*h+8*(lane/16)]);
            #pragma unroll
            for (U j=0; j<4; ++j)
                ldmatrix_x4(b[h][j],&p[slot].b[wn+16*j+lane%8+8*(lane/16)][16*h+8*((lane/8)%2)]);
        }
        #pragma unroll
        for (U i=0;i<2;++i) {
            #pragma unroll
            for (U j=0;j<8;++j) {
                U temp[2]={};
                mma_f16(temp,a[0][i],b[0][j/2]+2*(j%2));
                mma_f16(temp,a[1][i],b[1][j/2]+2*(j%2));
                #pragma unroll
                for (U h=0;h<2;++h) {
                    const float2 pair=__half22float2(*reinterpret_cast<half2 *>(&temp[h]));
                    acc[i][j][2*h]+=pair.x;
                    acc[i][j][2*h+1]+=pair.y;
                }
            }
        }
    }
    #pragma unroll
    for (U i=0;i<2;++i) {
        #pragma unroll
        for (U j=0;j<8;++j) {
            const U col=bn+wn+8*j+2*(lane%4);
            #pragma unroll
            for (U h=0;h<2;++h) {
                const U row=bm+wm+16*i+lane/4+8*h;
                *reinterpret_cast<float2 *>(y+row*rows+col)=make_float2(acc[i][j][2*h],acc[i][j][2*h+1]);
            }
        }
    }
}
// The smaller panel replaces half_gemm for complete 64-row groups.
// Keep weights on the left of MMA and accumulate each K=16 fragment
// directly into F32 in the same column order as that kernel.
template<bool packed>
__device__ __forceinline__ void narrow(const Byte *w, const float *x, float *y, U rows, U k, Panel<64> *p) {
    const U bm = blockIdx.x/(rows/64)*64, bn = blockIdx.x%(rows/64)*64;
    const U warp = threadIdx.x/32, lane = threadIdx.x%32;
    const U wr = (warp%2)*32, wt = (warp/2)*32;
    x += bm*k;
    w += static_cast<unsigned long long>(bn)*k*(packed?2:4);
    float acc[2][4][4] = {};
    stage<packed>(p[0],w,x,k,0);
    for (U pos=0; pos<k; pos+=32) {
        const U slot=(pos/32)%2;
        if (packed) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (pos+32<k) stage<packed>(p[slot^1],w,x,k,pos+32);
        #pragma unroll
        for (U h=0; h<2; ++h) {
            U a[2][4], b[2][4];
            #pragma unroll
            for (U i=0;i<2;++i) {
                ldmatrix_x4(a[i],&p[slot].b[wr+16*i+lane%16][16*h+8*(lane/16)]);
                ldmatrix_x4(b[i],&p[slot].a[wt+16*i+lane%8+8*(lane/16)][16*h+8*((lane/8)%2)]);
            }
            #pragma unroll
            for (U i=0;i<2;++i) {
                #pragma unroll
                for (U j=0;j<4;++j) {
                    const U *v = b[j/2] + 2*(j%2);
                    fp_mma(acc[i][j],a[i][0],a[i][1],a[i][2],a[i][3],v[0],v[1]);
                }
            }
        }
    }
    #pragma unroll
    for (U i=0;i<2;++i) {
        #pragma unroll
        for (U j=0;j<4;++j) {
            #pragma unroll
            for (U h=0;h<4;++h) {
                const U r=bn+wr+16*i+lane/4+8*(h/2);
                const U t=bm+wt+8*j+2*(lane%4)+h%2;
                y[t*rows+r]=acc[i][j][h];
            }
        }
    }
}
}

extern "C" __global__ void __launch_bounds__(128) dense_half(const Byte *w, const float *x, float *y, U rows, U k, U kind) {
    __shared__ dense16::Panel<128> tiles[2];
    if (kind==1) dense16::product<true>(w,x,y,rows,k,tiles);
    else dense16::product<false>(w,x,y,rows,k,tiles);
}

extern "C" __global__ void __launch_bounds__(128) dense_half64(const Byte *w, const float *x, float *y, U rows, U k, U kind) {
    __shared__ dense16::Panel<64> tiles[2];
    if (kind==1) dense16::narrow<true>(w,x,y,rows,k,tiles);
    else dense16::narrow<false>(w,x,y,rows,k,tiles);
}
