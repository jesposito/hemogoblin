// Candidate ports of Arm's expf (N = 32, shift path), plain and fused, checked against libm expf.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static const uint64_t T[32] = {
0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51, 0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d, 0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13, 0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540 };
static uint32_t b(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static int FUSE;
static double F(double a, double x, double c) { if (FUSE) return fma(a, x, c); volatile double p = a * x; return p + c; }
static float my(float x) {
    uint32_t top = (b(x) >> 20) & 0x7ff; double xd = x;
    if (top >= (b(88.0f) >> 20)) { if (b(x) == b(-INFINITY)) return 0.0f; if (top >= 0x7f8) return x + x; if (x > 0x1.62e42ep6f) return INFINITY; if (x < -0x1.9fe368p6f) return 0.0f; }
    double z = 0x1.71547652b82fep+0 * 32 * xd; volatile double kv = z + 0x1.8p+52; double kd = kv; uint64_t ki; memcpy(&ki, &kd, 8); kd -= 0x1.8p+52;
    double r = z - kd; uint64_t t = T[ki % 32] + (ki << 47); double s; memcpy(&s, &t, 8);
    double c0 = 0x1.c6af84b912394p-5 / 32 / 32 / 32, c1 = 0x1.ebfce50fac4f3p-3 / 32 / 32, c2 = 0x1.62e42ff0c52d6p-1 / 32;
    double zz = F(c0, r, c1), r2 = r * r, y = F(c2, r, 1.0); y = F(zz, r2, y); return (float) (y * s);
}
int main(void) {
    for (FUSE = 0; FUSE < 2; FUSE++) { long bad = 0, n = 0;
        for (uint32_t u = 0; u < 0x42d00000u; u += 97) { float x; memcpy(&x, &u, 4); bad += b(my(x)) != b(expf(x)); bad += b(my(-x)) != b(expf(-x)); n += 2; }
        printf("%s: %ld wrong of %ld\n", FUSE ? "fused" : "plain", bad, n); }
    uint64_t h = 0xcbf29ce484222325ULL; long n = 0;
    for (uint32_t u = 0; u < 0x42d00000u; u += 97) { float x; memcpy(&x, &u, 4); h = (h ^ b(expf(x))) * 0x100000001b3ULL; h = (h ^ b(expf(-x))) * 0x100000001b3ULL; n += 2; }
    printf("libm hash over %ld values: 0x%016llx\n", n, (unsigned long long) h);
    union { double d; uint64_t u; } k[4] = { { 0x1.71547652b82fep+0 * 32 }, { 0x1.c6af84b912394p-5 / 32 / 32 / 32 }, { 0x1.ebfce50fac4f3p-3 / 32 / 32 }, { 0x1.62e42ff0c52d6p-1 / 32 } };
    printf("consts 0x%016llx 0x%016llx 0x%016llx 0x%016llx; tops %x %x; lim %08x %08x\n", (unsigned long long) k[0].u, (unsigned long long) k[1].u, (unsigned long long) k[2].u, (unsigned long long) k[3].u, b(88.0f) >> 20, 0x7f8, b(0x1.62e42ep6f), b(-0x1.9fe368p6f));
}
