#pragma once

// Two or four query heads share one KV head. Each warp keeps sixteen rows of
// Q and the corresponding online attention result in registers. The
// shared K and V panels alternate between asynchronous loads and MMA.
namespace prompt_flash {
template<U D, U T> struct alignas(16) Panel {
    __half data[T][D];

    // Rotate the 16-byte segments so eight rows occupy distinct banks.
    __device__ __forceinline__ U address(U row, U col) {
        return U(__cvta_generic_to_shared(&data[row][col ^ ((row & 7)*8)]));
    }

    __device__ __forceinline__ void load(const __half *base, U stride, U left) {
        #pragma unroll
        for (U i=threadIdx.x; i<T*(D/8); i+=128) {
            U row=i/(D/8), col=i%(D/8)*8;
            const __half *src=base+min(row,left-1)*stride+col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(address(row,col)), "l"(src) : "memory");
        }
    }

    template<bool transpose>
    __device__ __forceinline__ uint4 fragment(U r, U c) {
        U lane=threadIdx.x%32;
        U p=address(r+lane%16,c+lane/16*8);
        uint4 v;
        if (transpose) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(p) : "memory");
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x),"=r"(v.z),"=r"(v.y),"=r"(v.w) : "r"(p) : "memory");
        }
        return v;
    }
};

__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void ready() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
}

// A row sees the `window` rows up to itself. With V below D a block makes one run of V value
// columns, so a head needs D/V times the blocks. `window` must not be zero.
template<U D, U T, U H=4, U V=D>
__device__ __forceinline__ void run(const float *q, const __half *keys, const __half *values,
                                     float *out, U heads, U kv_heads, U seen, U batch, float scale, U window=mask) {
    static_assert(V%64==0 && D%V==0, "a panel rotates its columns in groups of 64");
    __shared__ Panel<D,T> k;
    __shared__ Panel<V,T> v;
    const U block=blockIdx.x/(D/V), part=blockIdx.x%(D/V)*V;
    const U lane=threadIdx.x%32, h=block%(heads/H)*H+(threadIdx.x/32)%H;
    const U group=block/(heads/H)*(64/H);
    // With two heads the second warp pair covers the next sixteen rows.
    // The panel end must be uniform across warps at both barriers.
    const U first=group+threadIdx.x/32/H*16, sub=lane%4*2, row=first+lane/4;
    const U stride=kv_heads*D, offset=h/(heads/kv_heads)*D;
    const U past=seen-batch, end=min(seen,past+group+64/H);
    // No row of the block sees anything before its first row's window.
    const U begin=past+group>=window ? (past+group+1-window)/T*T : 0;
    keys+=offset;
    values+=offset+part;
    k.load(keys+begin*stride,stride,end-begin);
    commit();
    v.load(values+begin*stride,stride,end-begin);
    commit();
    U query[D/16][4];
    #pragma unroll
    for (U j=0;j<D/16;++j) {
        #pragma unroll
        for (U i=0;i<4;++i) {
            U t=min(row+8*(i%2),batch-1);
            auto p=*reinterpret_cast<const float2 *>(q+(t*heads+h)*D+16*j+sub+8*(i/2));
            query[j][i]=pack(p.x,p.y);
        }
    }
    float top[2]={-1e30f,-1e30f}, sum[2]={}, acc[V/8][4]={};
    for (U base=begin;base<end;base+=T) {
        const U next=base+T;
        float scores[T/8][4]={};
        ready();
        #pragma unroll
        for (U j=0;j<D/16;++j) {
            #pragma unroll
            for (U i=0;i<T/16;++i) {
                auto b=k.template fragment<false>(16*i,16*j);
                auto &a=query[j];
                fp_mma(scores[2*i],  a[0],a[1],a[2],a[3],b.x,b.y);
                fp_mma(scores[2*i+1],a[0],a[1],a[2],a[3],b.z,b.w);
            }
        }
        __syncthreads();
        if (next<end) k.load(keys+next*stride,stride,end-next);
        commit();
        U probs[T/16][4];
        #pragma unroll
        for (U r=0;r<2;++r) {
            U limit=past+row+8*r;
            float peak=top[r];
            #pragma unroll
            for (U j=0;j<T/8;++j) {
                #pragma unroll
                for (U i=0;i<2;++i) {
                    float &a=scores[j][2*r+i];
                    const U at=base+j*8+sub+i;
                    a=at<=limit && limit-at<window ? a*scale : -1e30f;
                    peak=fmaxf(peak,a);
                }
            }
            peak=fmaxf(peak,__shfl_xor_sync(mask,peak,2));
            peak=fmaxf(peak,__shfl_xor_sync(mask,peak,1));
            float factor=__expf(top[r]-peak);
            top[r]=peak;
            float total=0.f;
            #pragma unroll
            for (U j=0;j<T/8;++j) {
                float a=__expf(scores[j][2*r]-peak), b=__expf(scores[j][2*r+1]-peak);
                probs[j/2][j%2*2+r]=pack(a,b);
                total+=a+b;
            }
            total+=__shfl_xor_sync(mask,total,2);
            total+=__shfl_xor_sync(mask,total,1);
            sum[r]=sum[r]*factor+total;
            #pragma unroll
            for (U j=0;j<V/8;++j) {
                acc[j][2*r]*=factor;
                acc[j][2*r+1]*=factor;
            }
        }
        ready();
        #pragma unroll
        for (U i=0;i<T/16;++i) {
            #pragma unroll
            for (U j=0;j<V/16;++j) {
                auto b=v.template fragment<true>(16*i,16*j);
                auto &a=probs[i];
                fp_mma(acc[2*j],  a[0],a[1],a[2],a[3],b.x,b.y);
                fp_mma(acc[2*j+1],a[0],a[1],a[2],a[3],b.z,b.w);
            }
        }
        __syncthreads();
        if (next<end) v.load(values+next*stride,stride,end-next);
        commit();
    }
    #pragma unroll
    for (U i=0;i<2;++i) {
        if (row+8*i<batch) {
            float *dst=out+((row+8*i)*heads+h)*D+part+sub;
            #pragma unroll
            for (U j=0;j<V/8;++j) {
                *reinterpret_cast<float2 *>(dst+8*j)=make_float2(acc[j][2*i]/sum[i],acc[j][2*i+1]/sum[i]);
            }
        }
    }
}
}
