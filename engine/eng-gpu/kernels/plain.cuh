#pragma once
// Each warp reads a row in 512-column pieces. Exposing sixteen loads
// per lane lets the device fetch later terms during the FMA chain.
// Both storage types keep dot's lane assignment and reduction order.
template<typename T, bool pair>
__device__ __forceinline__ void plain_dot(const T *w, const T *v, const float *x,
                                          float *out, U k, bool add) {
    U i = threadIdx.x%32;
    float a=0, b=0;
    for (; i+15*32<k; i+=16*32) {
        #pragma unroll
        for (U j=0;j<16;++j) {
            a=__fmaf_rn(float(w[i+j*32]), x[i+j*32], a);
            if (pair) b=__fmaf_rn(float(v[i+j*32]), x[i+j*32], b);
        }
    }
    #pragma unroll
    for (U j=0;j<15;++j) {
        if (i+j*32<k) {
            a=__fmaf_rn(float(w[i+j*32]), x[i+j*32], a);
            if (pair) b=__fmaf_rn(float(v[i+j*32]), x[i+j*32], b);
        }
    }
    a=finish_dot(a);
    if (pair) b=finish_dot(b);
    if (threadIdx.x%32 == 0) *out = pair ? a/(1.f+expf(-a))*b : add ? *out+a : a;
}

// op 0 projects one matrix, 1 adds the residual, 2 projects Q/K/V,
// and 3 applies SwiGLU to the gate and up rows.
template<typename T>
__device__ __forceinline__ void plain(const T *w, const T *v, const T *z, const float *x,
                                      float *o, float *b, float *c, U rows, U k, U kv, U op) {
    U r = index1()/32;
    if (r>=rows+2*kv) return;
    if (op==3) {
        plain_dot<T,true>(w+r*k,v+r*k,x,o+r,k,false);
    } else {
        if (r>=rows) {
            r-=rows;
            if (r>=kv) { r-=kv; w=z; o=c; }
            else { w=v; o=b; }
        }
        plain_dot<T,false>(w+r*k,nullptr,x,o+r,k,op==1);
    }
}

#define PLAIN(name,T) extern "C" __global__ void name( \
        const T *w,const T *v,const T *z,const float *x,float *o,float *b,float *c, \
        U rows,U k,U kv,U op) { plain<T>(w,v,z,x,o,b,c,rows,k,kv,op); }
PLAIN(plain_f32,float)
PLAIN(plain_f16,half)
#undef PLAIN
