// Adapted from llama.cpp 4066b9d ggml/src/ggml-cuda/gated-delta-net-mma.cu
// and mma.cuh. MIT, see LICENSE-ggml. Each 256-thread block owns 32 value
// channels. Use gdn_single<16,32,2>'s split projection and prefetch, keeping
// the fused V convolution and the original order of every arithmetic chain.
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

template<int K,bool TA=false,bool TB=true,typename A,typename B>
__device__ __forceinline__ void product(Acc& dst,const A& a,const B& b,int r,int c) {
    #pragma unroll
    for (int k=0;k<K;k+=16) {
        auto ah=left<TA>(a,r,k,false), al=left<TA>(a,r,k,true);
        auto bh=right<TB>(b,c,k,false), bl=right<TB>(b,c,k,true);
        dst.add(al,bh);
        dst.add(ah,bl);
        dst.add(ah,bh);
    }
}

struct Scratch {
    Tile<16,128> q,k;
    Tile<128,32> state;
    Tile<16,16> p,inverse;
    Tile<16,32> delta,solved;
    float value[16][32], lower[16][16], prefix[16], beta[16];
};

extern "C" __global__ __launch_bounds__(256,2) void delta_chunk(float *qkv, const float *z,
        const float *beta, const float *alpha, U sqkv, U sz, U sb, U sa, const float *params,
        float *state, float *out, U d, U keys, float eps, U flags, U batch) {
    if (blockDim.x != 256) return;
    __shared__ Scratch s;
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    const int r=lane/4, j=lane%4*2, c=8*(warp%4)+j;
    const int start=(warp/4)*16;
    const U h=blockIdx.x/4, heads=gridDim.x/4, v0=blockIdx.x%4*32;
    const U vi=(2*keys+h)*128+v0;
    float *hist=state+(h*9+6)*128+v0;
    float *matrix=state+heads*9*128+(h*128+v0)*128;
    // One adjacent pair of positions per warp. Read the next pair's
    // three predecessors before this chunk overwrites raw V in place.
    // Only the first chunk can refer to the persistent history.
    const U pair = 2*warp;
    const float4 weights = reinterpret_cast<const float4 *>(params)[vi+lane];
    float v0_next, v1_next;
    auto stage_v = [&](U base) {
        const U t = base+pair;
        v0_next = v1_next = 0.f;
        if (t >= batch) return;
        const float *v = qkv+t*sqkv+vi+lane;
        const bool reset = flags&1;
        const float a = t>=3 ? v[-3*int(sqkv)] : (reset ? 0.f : hist[t*128+lane]);
        const float b = t>=2 ? v[-2*int(sqkv)] : (reset ? 0.f : hist[(t+1)*128+lane]);
        const float c = t>=1 ? v[-int(sqkv)] : (reset ? 0.f : hist[2*128+lane]);
        Channel filter{a,b,c,weights.x,weights.y,weights.z,weights.w};
        v0_next = filter.next(*v);
        if (t+1 < batch) v1_next = filter.next(v[sqkv]);
    };
    stage_v(0);
    Acc mem[4];
    #pragma unroll
    for(int a=0;a<4;++a) {
        #pragma unroll
        for(int i=0;i<4;++i)
            mem[a].f[i]=flags&1 ? 0.f : matrix[(c+i%2)*128+start+32*a+r+i/2*8];
    }
    auto stage = [&](U t, float4 &q, float4 &k) {
        q=k=make_float4(0,0,0,0);
        if (t<batch) {
            const float *row=out+(t*heads+h%keys)*128+lane*4;
            q=*reinterpret_cast<const float4 *>(row);
            k=*reinterpret_cast<const float4 *>(row+keys*128);
        }
    };
    float4 ahead_q, ahead_k;
    stage(warp, ahead_q, ahead_k);
    for (U base=0;base<batch;base+=16) {
        const U n=min(16u,batch-base);
        #pragma unroll
        for(int t=warp;t<16;t+=8) {
            float4 q=ahead_q, k=ahead_k;
            if (t>=8) stage(base+t,q,k);
            s.q.put(t,4*lane,q.x,q.y);
            s.q.put(t,4*lane+2,q.z,q.w);
            s.k.put(t,4*lane,k.x,k.y);
            s.k.put(t,4*lane+2,k.z,k.w);
        }
        s.value[pair][lane]=v0_next;
        s.value[pair+1][lane]=v1_next;
        if (warp==1) {
            float g=lane<n ? alpha[(base+lane)*sa+h] : 0.f;
            #pragma unroll
            for (int a=1;a<16;a*=2) {
                float prev=__shfl_up_sync(mask,g,a);
                if (lane>=a) g+=prev;
            }
            if (lane<16) {
                s.prefix[lane]=g;
                s.beta[lane]=lane<n ? beta[(base+lane)*sb+h] : 0.f;
            }
        }
        #pragma unroll
        for (int a=0;a<4;++a) mem[a].store(s.state,start+32*a+r,c);
        __syncthreads();

        if (base+16<batch) {
            stage(base+16+warp,ahead_q,ahead_k);
            stage_v(base+16);
        }
        // This kernel runs for at least 64 positions. All initial history
        // reads have crossed the first barrier, and these rows are still raw.
        if (base==0 && warp<3)
            hist[warp*128+lane] = qkv[(batch-3+warp)*sqkv+vi+lane];
        Acc qs={};
        if (warp<4) {
            // Two warps form strict lower beta K K^T and two form causal Q K^T.
            Acc gram={};
            product<128,false,false>(gram,warp<2?s.k:s.q,s.k,0,warp%2*8);
            #pragma unroll
            for (int b=0;b<2;++b) {
                const int t=r+b*8, col=warp%2*8+j;
                float pair[2];
                #pragma unroll
                for(int a=0;a<2;++a) {
                    const int u=col+a;
                    const float x=u<=t ? gram.f[b*2+a]*expf(s.prefix[t]-s.prefix[u]) : 0.f;
                    if (warp<2) s.lower[t][u]=u<t ? x*s.beta[t] : 0.f;
                    else pair[a]=x;
                }
                if (warp>=2) s.p.put(t,col,pair[0],pair[1]);
            }
        } else {
            // Warps four through seven project Q and K onto the state
            // while the other four form the two Gram products.
            Acc ks={};
            product<128>(qs,s.q,s.state,0,(warp-4)*8);
            product<128>(ks,s.k,s.state,0,(warp-4)*8);
            #pragma unroll
            for(int i=0;i<4;++i) {
                const int t=r+i/2*8;
                const float decay=expf(s.prefix[t]);
                qs.f[i]*=decay;
                ks.f[i]=s.beta[t]*(s.value[t][c+i%2]-decay*ks.f[i]);
            }
            ks.store(s.delta,r,c);
        }
        __syncthreads();

        // Each half warp solves one row of the unit lower triangular system.
        {
            const int t=warp*2+lane/16, u=lane%16;
            float x=t==u ? 1.f : -s.lower[t][u];
            #pragma unroll
            for (int pivot=14;pivot>=1;--pivot) {
                float p=__shfl_sync(mask,x,pivot,16);
                if (u<pivot && pivot<t) x-=p*s.lower[pivot][u];
            }
            float y=__shfl_down_sync(mask,x,1,16);
            if (!(u&1)) s.inverse.put(t,u,x,y);
        }
        __syncthreads();
        Acc solved={};
        if (warp>=4) {
            product<16>(solved,s.inverse,s.delta,0,(warp-4)*8);
            solved.store(s.solved,r,c);
        }
        __syncthreads();
        const float end=s.prefix[n-1];
        if (warp>=4) {
            product<16>(qs,s.p,s.solved,0,(warp-4)*8);
            #pragma unroll
            for(int i=0;i<4;++i) {
                const U t=r+i/2*8;
                if(t<n) qkv[(base+t)*sqkv+vi+c+i%2]=qs.f[i]*(1.f/sqrtf(128.f));
                solved.f[i]*=expf(end-s.prefix[t]);
            }
            solved.store(s.delta,r,c);
        }
        __syncthreads();
        #pragma unroll
        for (int a=0;a<4;++a) {
            #pragma unroll
            for (int i=0;i<4;++i) mem[a].f[i]*=expf(end);
            product<16,true>(mem[a],s.k,s.delta,start+32*a,(warp%4)*8);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int a=0;a<4;++a) {
        #pragma unroll
        for(int i=0;i<4;++i) matrix[(c+i%2)*128+start+32*a+r+i/2*8]=mem[a].f[i];
    }
}
