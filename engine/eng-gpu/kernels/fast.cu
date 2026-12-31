// Optional Ampere path. Follows ggml/src/ggml-cuda in llama.cpp at 050ee92d04c2, MIT: see NOTICE
// and LICENSE-ggml.
#include "packed_vector.cuh"

extern "C" __global__ void quantize(const float *x, Group *out, U k, U n, U affine) {
    U i = index1(), group = i / 8, lane = i % 8;
    if (group >= n * (k / 32)) return;
    const float *a = x + i * 4;
    float peak = 0, sum = 0;
    #pragma unroll
    for (U j = 0; j < 4; ++j) {
        peak = fmaxf(peak, fabsf(a[j]));
        sum += a[j];
    }
    #pragma unroll
    for (int offset = 4; offset; offset >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(mask, peak, offset, 8));
        sum += __shfl_xor_sync(mask, sum, offset, 8);
    }
    float inv = peak ? 127.f / peak : 0;
    U codes = 0;
    #pragma unroll
    for (U j = 0; j < 4; ++j) codes |= byte(int(roundf(a[j] * inv))) << (8*j);
    Group &b = out[group % (k/32) * n + group / (k/32)];
    b.q[lane] = codes;
    if (!lane) {
        float d = peak ? 1.f/inv : 0;
        b.d = affine ? half_round(d) : d;
        b.sum = affine ? half_round(sum) : 0;
    }
}

__device__ inline int4 mma32(U a, U b, U c, U d, U x, U y) {
    int4 r;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
        : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w)
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
    return r;
}
__device__ inline int4 mma16(U a, U b, U x) {
    int4 r;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{0,0,0,0};"
        : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "r"(a),"r"(b),"r"(x));
    return r;
}

// A warp owns 32 rows by 32 tokens. The four warps share each unpacked
// 64x32 panel and activation panel. Row pitch 9 separates shared banks.
struct Panel { U q[64][9]; float2 scale[64]; };

template<U kind>
__device__ __forceinline__ void tile(const Byte *w, const Group *x, float *y, U m, U k, U n) {
    __shared__ Panel a,b;
    U t = threadIdx.x, lane = t%32, r = t/2;
    U row = (blockIdx.x % ((m+63)/64))*64;
    U col = (blockIdx.x / ((m+63)/64))*64;
    U ar = (t/64)*32, bc = ((t/32)%2)*32;
    float acc[4][8] = {};
    #pragma unroll 1
    for (U z=0; z<k/32; ++z) {
        U g = (row+r < m ? row+r : 0)*(k/32)+z;
        const Group &v = x[z*n + (col+r < n ? col+r : 0)];
        float2 scale;
        #pragma unroll
        for (U j=0; j<4; ++j) {
            U l = j+4*(t%2);
            a.q[r][l] = codes4<kind>(w,g,l*4,scale);
            b.q[r][l] = v.q[l];
        }
        if (!(t%2)) {
            if (kind==12 || kind==13)
                scale=make_float2(half_round(scale.x),half_round(scale.y));
            a.scale[r] = scale;
            b.scale[r] = make_float2(v.d,v.sum);
        }
        __syncthreads();
        #pragma unroll
        for (U i=0; i<4; i+=2) {
            U u = ar+i*8+lane/4, h = lane%4;
            U p = a.q[u][h], q = a.q[u+8][h];
            U s = a.q[u][h+4], l = a.q[u+8][h+4];
            #pragma unroll
            for (U j=0; j<8; j+=2) {
                U vrow = bc+j*4+lane/4;
                U x0 = b.q[vrow][h], x1 = b.q[vrow][h+4];
                int4 d = (kind == 14 || kind == 17 || kind == 22) ? mma16(p,q,x0) : mma32(p,q,s,l,x0,x1);
                int4 e = (kind == 14 || kind == 17 || kind == 22) ? mma16(s,l,x1) : make_int4(0,0,0,0);
                #pragma unroll
                for (U f=0; f<4; ++f) {
                    float2 as = a.scale[u+8*(f/2)], bs = b.scale[bc+j*4+h*2+f%2];
                    float &sum=acc[i+f/2][j+f%2];
                    sum += as.x * bs.x * float(reinterpret_cast<int *>(&d)[f]);
                    if (kind==14 || kind==17 || kind==22) sum += as.y * bs.x * float(reinterpret_cast<int *>(&e)[f]);
                    if (kind==12 || kind==13) sum += as.y * bs.y;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (U i=0;i<4;++i) {
        U rr = row+ar+i*8+lane/4;
        #pragma unroll
        for (U j=0;j<8;++j) {
            U cc = col+bc+j/2*8+lane%4*2+j%2;
            if (rr<m && cc<n) y[cc*m+rr] = acc[i][j];
        }
    }
}
#define MMQ(K) extern "C" __global__ void mmq##K(const Byte *w,const Group *x,float *y,U m,U k,U n) {tile<K>(w,x,y,m,k,n);}
MMQ(12)
MMQ(13)
MMQ(14)
MMQ(8)
MMQ(6)
MMQ(2)
MMQ(16)
MMQ(17)
MMQ(18)
MMQ(22)
MMQ(20)
MMQ(21)
MMQ(23)

// Q8_1 for single-token matrix-vector products. In Q4_K and Q5_K
// the minimum term uses the sum of the integer activation codes.
extern "C" __global__ void quantize_one(const float *x, Group *out, U k) {
    U i = index1();
    if (i >= k) return;
    float peak = fabsf(x[i]);
    #pragma unroll
    for (int d=16; d; d/=2) peak = fmaxf(peak,__shfl_xor_sync(mask,peak,d));
    float delta = peak/127.f;
    int q = delta == 0 ? 0 : int(roundf(x[i]/delta));
    int sum = __reduce_add_sync(mask,q);
    Group &g = out[i/32];
    reinterpret_cast<signed char *>(g.q)[i%32] = q;
    if (i%32 == 0) {
        g.d = half_round(delta);
        g.sum = g.d*sum;
    }
}

// One warp computes the two projections of a SwiGLU row. Read each
// activation group once and preserve both independent reduction orders.
extern "C" __global__ void paired_gate(const Byte *gate, const Byte *up,
        const Group *x, float *out, U rows, U k) {
    U r = index1()/32, lane = threadIdx.x%32;
    if (r >= rows) return;
    float a = 0, b = 0;
    #pragma unroll 1
    for (U z=lane; z<k/32; z+=32) {
        U group = r*(k/32)+z;
        a += group_dot<12>(gate,group,x[z]);
        b += group_dot<12>(up,group,x[z]);
    }
    a = finish_vector(a);
    b = finish_vector(b);
    if (!lane) out[r] = a / (1.0f + expf(-a)) * b;
}

extern "C" __global__ void packed_qkv(const Byte *qw, const Byte *kw, const Byte *vw,
        const Group *x, float *q, float *k, float *v, U e, U kv, U vk) {
    U r = index1()/32;
    if (r >= e+2*kv) return;
    const Byte *w = r<e ? qw : r<e+kv ? kw : vw;
    float *y = r<e ? q : r<e+kv ? k : v;
    bool six = r>=e+kv && vk==14;
    r -= r<e ? 0 : r<e+kv ? e : e+kv;
    float a = six ? warp_vector<14>(w,x,r,e) : warp_vector<12>(w,x,r,e);
    if (threadIdx.x%32 == 0) y[r] = a;
}

extern "C" __global__ void packed_residual(const Byte *w, const Group *x,
        float *y, U rows, U k) {
    U r = index1()/32;
    if (r >= rows) return;
    float a = warp_vector<12>(w,x,r,k);
    if (threadIdx.x%32 == 0) y[r] += a;
}

template<U kind>
__device__ inline void vector_dot(const Byte *w, const Group *x, float *y, U m, U k, U n,
        const U *ids = nullptr, U fan = 1, U banks = 1, unsigned long long stride = 0) {
    U r = index1()/32, lane = threadIdx.x%32;
    if (r >= m*n) return;
    if (ids) {
        const U bank = ids[r/m];
        if (bank >= banks) return;
        w += bank * stride;
    }
    x += (r/m/fan)*(k/32);
    y += (r/m)*m;
    r %= m;
    float acc = 0;
    #pragma unroll 1
    for (U z=lane; z<k/32; z+=32) {
        int low=0, high=0;
        float2 a;
        #pragma unroll
        for (U j=0;j<8;++j) {
            int q = int(codes4<kind>(w,r*(k/32)+z,j*4,a));
            if (j<4) low = __dp4a(q,int(x[z].q[j]),low);
            else high = __dp4a(q,int(x[z].q[j]),high);
        }
        float val = (kind==14 || kind==17 || kind==22) ? a.x*low+a.y*high : a.x*(low+high);
        acc += val*x[z].d + (kind==12 || kind==13 ? a.y*x[z].sum : 0);
    }
    #pragma unroll
    for (int d=16;d;d/=2) acc += __shfl_down_sync(mask,acc,d);

    if (!lane) y[r] = acc;
}
#define MV(K) \
extern "C" __global__ void routed_mv##K(const Byte *w,const Group *x,float *y,U m,U k,U n, \
        const U *ids,U fan,U banks,unsigned long long stride) {vector_dot<K>(w,x,y,m,k,n,ids,fan,banks,stride);} \
extern "C" __global__ void mv##K(const Byte *w,const Group *x,float *y,U m,U k,U n) {vector_dot<K>(w,x,y,m,k,n);}
MV(12)
MV(13)
MV(14)
MV(8)
MV(6)
MV(2)
MV(16)
MV(17)
MV(18)
MV(22)
MV(20)
MV(21)
MV(23)

__device__ inline U pack(float a, float b) {
    return __half_as_ushort(__float2half(a)) | (U(__half_as_ushort(__float2half(b)))<<16);
}
__device__ inline void fp_mma(float *s, U a, U b, U c, U d, U x, U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(s[0]),"+f"(s[1]),"+f"(s[2]),"+f"(s[3])
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
}

// Dense and infrequently used GGML types. Convert only the two operand
// fragments to F16, accumulate directly to the F32 destination.
extern "C" __global__ void half_gemm(const Byte *w, const float *x, float *y,
                                      U m, U k, U n, U kind) {
    U warp=index1()/32, lane=threadIdx.x%32, rows=(m+15)/16;
    U r=warp%rows*16+lane/4, c=warp/rows*8, h=lane%4*2;
    if (c>=n) return;
    float acc[4]={};
    for (U z=0;z<k;z+=16) {
        U a[4], b[2];
        #pragma unroll
        for (U i=0;i<4;++i) {
            U row = r+8*(i%2);
            U p = row*k+z+h+8*(i/2);
            a[i] = row<m ? pack(weight(w,p,kind),weight(w,p+1,kind)) : 0;
        }
        #pragma unroll
        for (U i=0;i<2;++i) {
            U col = c+lane/4;
            U p = col*k+z+h+8*i;
            b[i] = col<n ? pack(x[p],x[p+1]) : 0;
        }
        fp_mma(acc,a[0],a[1],a[2],a[3],b[0],b[1]);
    }
    #pragma unroll
    for (U i=0;i<4;++i) {
        U rr=r+8*(i/2), cc=c+h+(i%2);
        if (rr<m && cc<n) y[cc*m+rr]=acc[i];
    }
}

extern "C" __global__ void cache_half(const float *k,const float *v,
                                      __half *keys,__half *values,U count) {
    U i=index1();
    if (i<count) { keys[i]=__float2half(k[i]); values[i]=__float2half(v[i]); }
}

// A warp keeps sixteen query rows and their softmax state in registers.
// Advance the causal frontier in 16-key tiles. There is no score matrix.
template<U D>
__device__ void flash(const float *q,const __half *keys,const __half *values,
                      float *out,U heads,U kv_heads,U seen,U batch,float scale) {
    U warp=index1()/32, lane=threadIdx.x%32, h=warp%heads;
    U first=(warp/heads)*16, sub=lane%4*2;
    if (first>=batch) return;
    U r = first+lane/4, kh=h/(heads/kv_heads);
    U end=min(seen,seen-batch+first+16);
    float top[2]={-1e30f,-1e30f}, sum[2]={};
    float result[D/8][4]={};
    U query[D/16][4];
    #pragma unroll
    for (U z=0;z<D/16;++z) {
        #pragma unroll
        for (U i=0;i<4;++i) {
            U row=r+8*(i%2), p=(row*heads+h)*D+16*z+sub+8*(i/2);
            query[z][i]=row<batch ? pack(q[p],q[p+1]) : 0;
        }
    }
    for (U base=0;base<end;base+=16) {
        float score[2][4]={};
        #pragma unroll
        for (U z=0;z<D/16;++z) {
            #pragma unroll
            for (U j=0;j<2;++j) {
                U col=base+lane/4+8*j;
                U p=(min(col,seen-1)*kv_heads+kh)*D+16*z+sub;
                const auto *b = reinterpret_cast<const U *>(keys+p);
                fp_mma(score[j],query[z][0],query[z][1],query[z][2],query[z][3],b[0],b[4]);
            }
        }
        U probs[4];
        #pragma unroll
        for (U a=0;a<2;++a) {
            U limit=seen-batch+r+8*a;
            float peak=top[a], lane_sum=0;
            #pragma unroll
            for (U j=0;j<4;++j) {
                float &s=score[j/2][2*a+j%2];
                s = base+8*(j/2)+sub+j%2 <= limit ? s*scale : -1e30f;
                peak = fmaxf(peak,s);
            }
            peak=fmaxf(peak,__shfl_xor_sync(mask,peak,2));
            peak=fmaxf(peak,__shfl_xor_sync(mask,peak,1));
            float factor=__expf(top[a]-peak);
            top[a]=peak;
            #pragma unroll
            for (U j=0;j<2;++j) {
                float p=__expf(score[j][2*a]-peak);
                float b=__expf(score[j][2*a+1]-peak);
                probs[2*j+a]=pack(p,b);
                lane_sum+=p+b;
            }
            lane_sum+=__shfl_xor_sync(mask,lane_sum,2);
            lane_sum+=__shfl_xor_sync(mask,lane_sum,1);
            sum[a]=sum[a]*factor+lane_sum;
            #pragma unroll
            for (U j=0;j<D/8;++j) {
                result[j][2*a]*=factor;
                result[j][2*a+1]*=factor;
            }
        }
        #pragma unroll
        for (U j=0;j<D/8;++j) {
            U b[2];
            #pragma unroll
            for (U z=0;z<2;++z) {
                U col=base+sub+8*z;
                U p=kh*D+8*j+lane/4;
                U lo=min(col,seen-1)*kv_heads*D+p, hi=min(col+1,seen-1)*kv_heads*D+p;
                b[z]=__half_as_ushort(values[lo]) | (U(__half_as_ushort(values[hi]))<<16);
            }
            fp_mma(result[j],probs[0],probs[1],probs[2],probs[3],b[0],b[1]);
        }
    }
    #pragma unroll
    for (U j=0;j<D/8;++j) {
        #pragma unroll
        for (U i=0;i<4;++i) {
            U row=r+8*(i/2);
            if (row<batch) out[(row*heads+h)*D+8*j+sub+i%2]=result[j][i]/sum[i/2];
        }
    }
}
#include "prompt_flash.cuh"
template<U D>
__device__ __forceinline__ void prefill(const float *q,const __half *keys,const __half *values,float *out,
                                          U heads,U kv_heads,U seen,U batch,float scale) {
    if (batch>=16 && (heads/kv_heads)%4==0) {
        prompt_flash::run<D,16>(q,keys,values,out,heads,kv_heads,seen,batch,scale);
    } else {
        flash<D>(q,keys,values,out,heads,kv_heads,seen,batch,scale);
    }
}
#define FLASH(D) extern "C" __global__ void flash##D(const float *q,const __half *k,const __half *v,float *out,U heads,U kv_heads,U seen,U batch,float scale) {prefill<D>(q,k,v,out,heads,kv_heads,seen,batch,scale);}
FLASH(64)
FLASH(128)

// Decode has only one query row. Four warps walk disjoint parts of the
// prefix and combine their online softmax states using one block barrier.
template<U D>
__device__ void attend_one(const float *q,const __half *keys,const __half *values,
                           float *out,U heads,U kv_heads,U seen,float scale) {
    __shared__ float maxima[4], sums[4], vectors[4][D];
    U h=blockIdx.x, lane=threadIdx.x%32, warp=threadIdx.x/32;
    U kh=h/(heads/kv_heads);
    float result[D/32]={};
    float peak=-1e30f, sum=0;
    for (U t=warp;t<seen;t+=4) {
        U base=(t*kv_heads+kh)*D+lane;
        float score=0;
        #pragma unroll
        for (U j=0;j<D/32;++j)
            score+=q[h*D+lane+j*32]*__half2float(keys[base+j*32]);
        #pragma unroll
        for (int d=16;d;d/=2) score+=__shfl_xor_sync(mask,score,d);
        score*=scale;
        float next=fmaxf(peak,score), p=__expf(score-next), previous=__expf(peak-next);
        #pragma unroll
        for (U j=0;j<D/32;++j)
            result[j]=previous*result[j]+p*__half2float(values[base+32*j]);
        sum=previous*sum+p;
        peak=next;
    }
    #pragma unroll
    for (U j=0;j<D/32;++j) vectors[warp][lane+32*j]=result[j];
    if (!lane) { maxima[warp]=peak; sums[warp]=sum; }
    __syncthreads();
    U i=threadIdx.x;
    if (i>=D) return;
    float top=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
    float numerator=0, denominator=0;
    #pragma unroll
    for (U j=0;j<4;++j) {
        float factor=__expf(maxima[j]-top);
        numerator+=vectors[j][i]*factor;
        denominator+=sums[j]*factor;
    }
    out[h*D+i]=numerator/denominator;
}
#define STEP(D) extern "C" __global__ void step##D(const float *q,const __half *k,const __half *v,float *out,U heads,U kv_heads,U seen,float scale) {attend_one<D>(q,k,v,out,heads,kv_heads,seen,scale);}
STEP(64)
STEP(128)
#include "hgemm.cuh"

// Replayed kernels read a device-side position and token. Stream zero
// orders this write after the preceding argmax, before graph launch.
extern "C" __global__ void seed_step(U *cursor, const U *ids, U token, U pos) {
    if (index1() == 0) {
        cursor[0] = pos;
        cursor[1] = token == 0xffffffffu ? ids[0] : token;
    }
}

// Match the separate multiply and add instructions of rotate in block.cu.
// Each lane owns a pair, so cached K and V can be written immediately.
extern "C" __global__ void step_rotate(float *q, const float *k, const float *v,
    __half *keys, __half *values, const float *table, const U *cursor, U head, U e, U kv) {
    U i = 2 * index1();
    if (i >= e + kv) return;
    bool key = i >= e;
    if (key) i -= e;
    const float *src = key ? k : q;
    unsigned long long at = (unsigned long long)(cursor ? cursor[0] : 0) * head + i % head;
    float c = table[at], s = table[at+1], a = src[i], b = src[i+1];
    float left = __fsub_rn(__fmul_rn(a,c), __fmul_rn(b,s));
    float right = __fadd_rn(__fmul_rn(a,s), __fmul_rn(b,c));
    if (key) {
        unsigned long long p = (unsigned long long)(cursor ? cursor[0] : 0) * kv + i;
        keys[p] = __float2half(left);
        keys[p+1] = __float2half(right);
        values[p] = __float2half(v[i]);
        values[p+1] = __float2half(v[i+1]);
    } else {
        q[i] = left;
        q[i+1] = right;
    }
}

#define REPLAY(D) extern "C" __global__ void replay##D(const float *q,const __half *k,const __half *v,float *out,U heads,U kv_heads,const U *cursor,float scale) {attend_one<D>(q,k,v,out,heads,kv_heads,cursor[0]+1,scale);}
REPLAY(64)
REPLAY(128)

// Convert each weight once for the prompt. Dense tiles can then stage
// the same packed matrix for every 64-token panel.
extern "C" __global__ void plain_pack(const float4 *w, half2 *out, U n) {
    U i=index1();
    if (i>=n/4) return;
    const float4 a=w[i];
    out[2*i]=__floats2half2_rn(a.x,a.y);
    out[2*i+1]=__floats2half2_rn(a.z,a.w);
}

#include "best.cuh"

#include "sequence.cuh"
