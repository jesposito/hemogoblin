// Fast mode's BF16 index projections: the 64 x 64 tile of eng-gpu/kernels/hgemm.cuh (from
// exllamav3, MIT: see eng-gpu/NOTICE) with BF16 factors. Refresh with `make index-ptx`.
using U = unsigned;
using H = unsigned short;

static __device__ __forceinline__ U at(const void *p) { return static_cast<U>(__cvta_generic_to_shared(p)); }
static __device__ __forceinline__ void load4(U *r, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at(p)));
}
static __device__ __forceinline__ void mul(float *s, const U *a, const U *b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// The activations are common to both matrix products.
static __device__ __forceinline__ U pair(float a, float b) {
    U v;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(v) : "f"(b), "f"(a));
    return v;
}
extern "C" __global__ void index_pack(const float4 *in, uint2 *out) {
    U i = blockIdx.x * 128 + threadIdx.x;
    float4 v = in[i];
    out[i] = make_uint2(pair(v.x,v.y),pair(v.z,v.w));
}

namespace packed {
static __device__ __forceinline__ H *cell(H *p, U r, U c) {
    return p + ((r*32 + c) ^ ((r/2 & 7)*8));
}
template<U R>
static __device__ __forceinline__ void fetch(H *p,const H *in) {
    #pragma unroll
    for (U i=threadIdx.x; i<R*4; i+=128) {
        U r=i/4, c=i%4*8;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::
            "r"(at(cell(p,r,c))),"l"(in+r*2048+c):"memory");
    }
}
template<U R,U T>
struct alignas(16) Tile {
    H w[R*32], x[T*32];
    __device__ __forceinline__ void fill(const H *a,const H *b) {
        fetch<R>(w,a);
        fetch<T>(x,b);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};

template<U R,U T>
__device__ __forceinline__ void run(const H *w,const H *x,float *y,U rows) {
    constexpr U I=R/32, J=T/32;
    __shared__ Tile<R,T> q[3];
    const U row=blockIdx.x%(rows/R)*R, tok=blockIdx.x/(rows/R)*T;
    const U lane=threadIdx.x%32, wr=threadIdx.x/32%2*(R/2), wt=threadIdx.x/64*(T/2);
    w+=row*2048;
    x+=tok*2048;
    float acc[I][2*J][4]={};
    q[0].fill(w,x);
    q[1].fill(w+32,x+32);
    #pragma unroll 3
    for (U g=0;g<64;g++) {
        auto &f=q[g%3];
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (g<62) q[(g+2)%3].fill(w+32*(g+2),x+32*(g+2));
        else asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for (U p=0;p<32;p+=16) {
            U a[I][4],b[J][4];
            #pragma unroll
            for (U i=0;i<I;i++) load4(a[i],cell(f.w,wr+16*i+lane%16,p+8*(lane/16)));
            #pragma unroll
            for (U j=0;j<J;j++) load4(b[j],cell(f.x,wt+16*j+lane%8+8*(lane/16),p+8*(lane/8%2)));
            #pragma unroll
            for (U i=0;i<I;i++) {
                #pragma unroll
                for (U j=0;j<J*2;j++) mul(acc[i][j],a[i],b[j/2]+2*(j%2));
            }
        }
    }
    #pragma unroll
    for (U i=0;i<I;i++) {
        #pragma unroll
        for (U j=0;j<2*J;j++) {
            #pragma unroll
            for (U k=0;k<4;k++)
                y[(tok+wt+8*j+2*(lane%4)+k%2)*rows+row+wr+i*16+lane/4+8*(k/2)] = acc[i][j][k];
        }
    }
}
}
#define INDEX(R,T) extern "C" __global__ void index_##R##_##T(const H *w,const H *x,float *y,U rows) { packed::run<R,T>(w,x,y,rows); }
INDEX(64,64)
INDEX(32,32)
