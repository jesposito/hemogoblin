// Qwen4Exp grouped-query prefill. Eight adjacent queries share each
// sequence of keys and values. Adjacent ranks visit one selected pool.
#include <cuda_fp16.h>
using U = unsigned;
static __device__ __forceinline__ U pack(float a, float b) {
    return __half_as_ushort(__float2half(a)) | (U(__half_as_ushort(__float2half(b)))<<16);
}
static __device__ __forceinline__ U pair(const float *x) {
    float2 v = *reinterpret_cast<const float2 *>(x);
    return pack(v.x, v.y);
}
static __device__ __forceinline__ U rank_pos(const U *list, U rank, U seen, U kept) {
    if (!kept) return rank < seen ? rank : 0;
    if (rank < kept*4) return list[rank/4]*4 + rank%4;
    const U i = (seen & ~3u) + rank-kept*4;
    return i < seen ? i : 0;
}
static __device__ __forceinline__ U visible(U seen, U kept) {
    return kept ? kept*4 + seen%4 : seen;
}
static __device__ __forceinline__ void mul(float *v, U a, U b, U c, U d, U x, U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
}
static __device__ __forceinline__ U two(const float *base, U i, U stride, U half) {
    if (half) {
        const unsigned short *h = (const unsigned short *)base;
        return h[i] | (U(h[i+stride]) << 16);
    }
    return pack(base[i],base[i+stride]);
}

// A warp reads 16 rows of transposed K across the same eight query heads.
extern "C" __global__ void group_dot(const float *q, const float *k, float *prob,
        const U *pools, U pos0, U n, U width, U pitch, U kept, U half) {
    U warp=(blockIdx.x*128+threadIdx.x)/32, lane=threadIdx.x%32;
    const U tiles=(width+15)/16, group=warp/tiles, t=group/2;
    const U r=warp%tiles*16, h=lane/4, z=lane%4*2;
    const U seen=pos0+t+1, m=visible(seen,kept);
    if (t>=n || r>=m) return;
    const U *list=pools+t*kept;
    U a=rank_pos(list,r+h,seen,kept);
    U b=rank_pos(list,r+h+8,seen,kept);
    float sum[4]={};
    #pragma unroll
    for (U j=0; j<256; j+=16) {
        const U s=((group%2)*256+j+z)*pitch;
        const float *v=q+(group*8+h)*256+j+z;
        mul(sum,two(k,s+a,pitch,half),two(k,s+b,pitch,half),
                two(k,s+a+8*pitch,pitch,half),two(k,s+b+8*pitch,pitch,half),
                pair(v),pair(v+8));
    }
    float *p=prob+(group*width+r+h)*8+z;
    if (r+h<m) { p[0]=sum[0]*(1.f/16); p[1]=sum[1]*(1.f/16); }
    if (r+h+8<m) { p[64]=sum[2]*(1.f/16); p[65]=sum[3]*(1.f/16); }
}

template<bool MAX>
static __device__ __forceinline__ float combine(float a,float b) {
    return MAX ? fmaxf(a,b) : a+b;
}
template<bool MAX>
static __device__ __forceinline__ float reduce(float x, float *part) {
    const U u=threadIdx.x;
    x=combine<MAX>(x,__shfl_xor_sync(0xffffffffu,x,8));
    x=combine<MAX>(x,__shfl_xor_sync(0xffffffffu,x,16));
    if (u%32<8) part[u/32*8+u%8]=x;
    __syncthreads();
    x=part[u%32];
    x=combine<MAX>(x,__shfl_xor_sync(0xffffffffu,x,8));
    x=combine<MAX>(x,__shfl_xor_sync(0xffffffffu,x,16));
    __syncthreads();
    return x;
}
extern "C" __global__ void group_softmax(float *prob,U pos0,U width,U kept) {
    __shared__ float part[32];
    const U group=blockIdx.x,m=visible(pos0+group/2+1,kept)*8;
    float *p=prob+group*width*8;
    float v=-3.4e38f;
    for (U i=threadIdx.x;i<m;i+=128) v=fmaxf(v,p[i]);
    const float mx=reduce<true>(v,part);
    float s=0;
    for (U i=threadIdx.x;i<m;i+=128) { p[i]=expf(p[i]-mx); s+=p[i]; }
    const float inv=1.f/reduce<false>(s,part);
    for (U i=threadIdx.x;i<m;i+=128) p[i]*=inv;
}

static __device__ __forceinline__ U pair_v(const float *base,U x,U y,U half) {
    if (half) {
        const unsigned short *h=(const unsigned short *)base;
        return h[x] | (U(h[y])<<16);
    }
    return pack(base[x],base[y]);
}
// A warp forms 16 channels by eight heads. Never load a rejected pool.
template<bool Split>
static __device__ __forceinline__ void compute_values(const float *prob,const float *values,const U *pools,
        const float *gates,float *out,U pos0,U width,U kept,U half,U parts) {
    const U warp=(blockIdx.x*128+threadIdx.x)/32, lane=threadIdx.x%32;
    const U part=Split ? warp/32 : 0;
    const U group=Split ? warp/16%2 : warp/16,t=group/2, seen=pos0+t+1, m=visible(seen,kept);
    const U h=lane/4, z=lane%4*2, col=warp%16*16+h;
    const U *list=pools+t*kept;
    float sum[4]={};
    const U tiles=(m+15)/16;
    const U first=Split ? (tiles*part/parts)*16 : 0;
    const U end=Split ? (tiles*(part+1)/parts)*16 : m;
    #pragma unroll 2
    for(U i=first;i<end;i+=16) {
        const U j=i+z;
        const U base=group%2*256+col;
        const U a=base+rank_pos(list,j,seen,kept)*512;
        const U b=base+rank_pos(list,j+1,seen,kept)*512;
        const U c=base+rank_pos(list,j+8,seen,kept)*512;
        const U d=base+rank_pos(list,j+9,seen,kept)*512;
        const float *p=prob+(group*width+j)*8+h;
        const U x=pack(j<m?p[0]:0.f,j+1<m?p[8]:0.f);
        const U y=pack(j+8<m?p[64]:0.f,j+9<m?p[72]:0.f);
        mul(sum,pair_v(values,a,b,half),pair_v(values,a+8,b+8,half),
                pair_v(values,c,d,half),pair_v(values,c+8,d+8,half),x,y);
    }
    #pragma unroll
    for(U i=0;i<4;++i) {
        const U head=group*8+z+i%2, j=col+i/2*8;
        if (Split) out[part*4096+head*256+j]=sum[i];
        else out[head*256+j]=sum[i]/(1.f+expf(-gates[(head*2+1)*256+j]));
    }
}


extern "C" __global__ void group_values(const float *prob,const float *values,const U *pools,
        const float *gates,float *out,U pos0,U width,U kept,U half) {
    compute_values<false>(prob,values,pools,gates,out,pos0,width,kept,half,1);
}

// One token. Each group of eight blocks computes a consecutive range
// of 16-cell tiles. Store its 16 by 256 ungated float results.
extern "C" __global__ void partial_values(const float *prob,const float *values,const U *pools,
        float *out,U pos0,U width,U kept,U half,U parts) {
    compute_values<true>(prob,values,pools,nullptr,out,pos0,width,kept,half,parts);
}

extern "C" __global__ void merge_values(const float *partials,const float *gates,float *out,U parts) {
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    float sum=0.f;
    #pragma unroll 8
    for(U p=0;p<parts;++p) sum+=partials[p*4096+i];
    out[i]=sum/(1.f+expf(-gates[(i/256*2+1)*256+i%256]));
}

// A multiple of 64 rows in groups of four, start aligned to a pool. Record up to
// 4*512 distinct whole pools, then one causal tail when it isn't among them.
static __device__ __forceinline__ U left(U b, U lane) { return __popc(b & ((1u << lane)-1)); }

extern "C" __global__ void make_four(const U *flags, uint4 *links, U *counts, U pos0) {
    __shared__ uint4 masks[512];
    __shared__ U totals[5][4];
    const U g=blockIdx.x, lane=threadIdx.x%32, w=threadIdx.x/32;
    const U stride=pos0/4+gridDim.x, last=pos0/4+g, part=(last+128)/128;
    const U *f=flags+g*4*stride;
    U acc[5]={};
    for(U j=0;j<part;++j) {
        const U k=w*part+j, p=k*32+lane;
        U b[4];
        #pragma unroll
        for(U r=0;r<4;++r) {
            bool pick=p<last ? f[r*stride+p]!=0 : p==last && (r!=3 || f[r*stride+p]!=0);
            b[r]=__ballot_sync(0xffffffffu,pick);
            acc[r]+=__popc(b[r]);
        }
        acc[4]+=__popc(b[0]|b[1]|b[2]|b[3]);
        if(!lane) masks[k]=make_uint4(b[0],b[1],b[2],b[3]);
    }
    #pragma unroll
    for(U i=0;i<5;++i) if(!lane) totals[i][w]=acc[i];
    __syncthreads();
    #pragma unroll
    for(U i=0;i<5;++i) {
        acc[i]=0;
        #pragma unroll
        for(U k=0;k<3;++k) if(k<w) acc[i]+=totals[i][k];
    }
    for(U j=0;j<part;++j) {
        const U k=w*part+j;
        uint4 v=masks[k];
        U b[5]={v.x,v.y,v.z,v.w,v.x|v.y|v.z|v.w};
        U code[4];
        #pragma unroll
        for(U r=0;r<4;++r) {
            code[r]=(b[r]&(1u<<lane)) ? acc[r]+left(b[r],lane) : 65535;
            acc[r]+=__popc(b[r]);
        }
        if(b[4]&(1u<<lane)) {
            links[g*2049+acc[4]+left(b[4],lane)]=make_uint4(32*k+lane,code[0]|(code[1]<<16),code[2]|(code[3]<<16),0);
        }
        acc[4]+=__popc(b[4]);
    }
    if(threadIdx.x==127) counts[g]=acc[4];
}

// Reuse each K fragment across four neighbouring queries. Scatter
// back into the unmodified softmax layout, in compact position order.
extern "C" __global__ void dot_four(const float *q, const float *k, float *prob,
        const uint4 *links, const U *counts, U pitch, U tiles) {
    U warp=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    U group=warp/tiles, g=group/2, kv=group%2;
    U tile=(warp%tiles)*4,h=lane/4,z=lane%4*2;
    U n=counts[g];
    if(tile>=n) return;
    const uint4 *src=links+g*2049;
    uint4 u=tile+h/4<n ? src[tile+h/4] : make_uint4(0,~0u,~0u,0);
    uint4 v=tile+2+h/4<n ? src[tile+2+h/4] : make_uint4(0,~0u,~0u,0);
    const U i=u.x*4+h%4, j=v.x*4+h%4;
    float sum[4][4]={};
    #pragma unroll 4
    for(U d=0;d<256;d+=16) {
        U at=(kv*256+d+z)*pitch;
        U a=two(k,at+i,pitch,1), b=two(k,at+j,pitch,1);
        U c=two(k,at+i+8*pitch,pitch,1), e=two(k,at+j+8*pitch,pitch,1);
        #pragma unroll
        for(U r=0;r<4;++r) {
            const float *x=q+(((g*4+r)*2+kv)*8+h)*256+d+z;
            mul(sum[r],a,b,c,e,pair(x),pair(x+8));
        }
    }
    #pragma unroll
    for(U r=0;r<4;++r) {
        float *dst=prob+((g*4+r)*2+kv)*2051*8+z;
        U ra=((r<2?u.y:u.z)>>(16*(r%2)))&65535;
        U rb=((r<2?v.y:v.z)>>(16*(r%2)))&65535;
        U sa=ra*4+h%4, sb=rb*4+h%4;
        if(sa<2048+(r+1)%4) {
            dst[sa*8]=sum[r][0]*(1.f/16);
            dst[sa*8+1]=sum[r][1]*(1.f/16);
        }
        if(sb<2048+(r+1)%4) {
            dst[sb*8]=sum[r][2]*(1.f/16);
            dst[sb*8+1]=sum[r][3]*(1.f/16);
        }
    }
}

// Eight queries share one KV head. Four warps each process two tokens
// across eight query heads, updating an online softmax in 32-cell tiles.
namespace masked {
constexpr U mask=0xffffffffu;
template<U D, U T> struct alignas(16) Panel {
    __half data[T*D];

    // Rotate 16-byte segments within a 128-byte line. On a narrow
    // transposed key tile a line spans several rows, so include the
    // low row bits in the permutation as well as the column.
    __device__ __forceinline__ U address(U row, U col) {
        const U linear = row*D + col;
        const U rot = (D < 64 ? linear/64 : row) & 7;
        return U(__cvta_generic_to_shared(&data[linear ^ (rot*8)]));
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

    // Key cache is transposed: each row contains one channel over T cells.
    __device__ __forceinline__ void load_keys(const __half *base, U pitch, U left) {
        #pragma unroll
        for (U i=threadIdx.x; i<T*(D/8); i+=128) {
            U row=i/(D/8), col=i%(D/8)*8;
            const __half *src=base+row*pitch+(col<left ? col : 0);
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

template<U T>
__device__ __forceinline__ void run(const float *q, const __half *keys, const __half *values,
        const U *flags, const float *gates, float *out, U pos, U pitch, U pools) {
    constexpr U D=256;
    __shared__ Panel<T,D> k;
    __shared__ Panel<D,T> v;
    const U lane=threadIdx.x%32, kv=blockIdx.x%2;
    const U first=blockIdx.x/2*8, sub=lane%4*2, row=first+threadIdx.x/32*2;
    const U heads=16, h=kv*8+lane/4, stride=2*D, end=pos+first+8;
    keys+=kv*D*pitch;
    values+=kv*D;
    k.load_keys(keys,pitch,end);
    commit();
    v.load(values,stride,end);
    commit();
    U query[D/16][4];
    #pragma unroll
    for (U j=0;j<D/16;++j) {
        #pragma unroll
        for (U i=0;i<4;++i) {
            U t=row+i%2;
            auto p=*reinterpret_cast<const float2 *>(q+(t*heads+h)*D+16*j+sub+8*(i/2));
            query[j][i]=pack(p.x,p.y);
        }
    }
    float top[2]={-1e20f,-1e20f}, sum[2]={}, acc[D/8][4]={};
    for (U base=0;base<end;base+=T) {
        const U next=base+T;
        float scores[T/8][4]={};
        ready();
        #pragma unroll
        for (U j=0;j<D/16;++j) {
            #pragma unroll
            for (U i=0;i<T/16;++i) {
                auto b=k.template fragment<true>(16*j,16*i);
                auto &a=query[j];
                mul(scores[2*i],  a[0],a[1],a[2],a[3],b.x,b.y);
                mul(scores[2*i+1],a[0],a[1],a[2],a[3],b.z,b.w);
            }
        }
        __syncthreads();
        if (next<end) k.load_keys(keys+next,pitch,end-next);
        commit();
        U probs[T/16][4];
        #pragma unroll
        for (U r=0;r<2;++r) {
            U limit=pos+row+r;
            float peak=top[r];
            #pragma unroll
            for (U j=0;j<T/8;++j) {
                #pragma unroll
                for (U i=0;i<2;++i) {
                    float &a=scores[j][2*r+i];
                    U cell=base+j*8+sub+i;
                    bool live=cell<=limit && (!pools || cell/4>=(limit+1)/4 || flags[(row+r)*pools+cell/4]);
                    a=live ? a*0.0625f : -1e30f;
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
            for (U j=0;j<D/8;++j) {
                acc[j][2*r]*=factor;
                acc[j][2*r+1]*=factor;
            }
        }
        ready();
        #pragma unroll
        for (U i=0;i<T/16;++i) {
            #pragma unroll
            for (U j=0;j<D/16;++j) {
                auto b=v.template fragment<true>(16*i,16*j);
                auto &a=probs[i];
                mul(acc[2*j],  a[0],a[1],a[2],a[3],b.x,b.y);
                mul(acc[2*j+1],a[0],a[1],a[2],a[3],b.z,b.w);
            }
        }
        __syncthreads();
        if (next<end) v.load(values+next*stride,stride,end-next);
        commit();
    }
    #pragma unroll
    for (U i=0;i<2;++i) {
        {
            U head=(row+i)*heads+h;
            float *dst=out+head*D+sub;
            const float *gate=gates+(head*2+1)*D+sub;
            #pragma unroll
            for (U j=0;j<D/8;++j) {
                *reinterpret_cast<float2 *>(dst+8*j)=make_float2(acc[j][2*i]/sum[i]/(1.f+expf(-gate[8*j])),acc[j][2*i+1]/sum[i]/(1.f+expf(-gate[8*j+1])));
            }
        }
    }
}
}

extern "C" __global__ void mask8_32(const float *q, const __half *k, const __half *v,
        const U *flags, const float *gate, float *out, U pos, U pitch, U pools) {
    masked::run<32>(q, k, v, flags, gate, out, pos, pitch, pools);
}
