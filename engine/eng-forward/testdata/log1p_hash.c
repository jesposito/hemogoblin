// Prints the hash `log1p_c` is tested against: libm's log1pf over a walk of [2^-15, 2^30).
// cc -O2 log1p_hash.c -lm && ./a.out
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint64_t hash = 0xcbf29ce484222325u;
    for (uint32_t u = 0x38000000u; u < 0x4e800000u; u += 97) {
        float x;
        memcpy(&x, &u, 4);
        volatile float v = x;
        float y = log1pf(v);
        uint32_t b;
        memcpy(&b, &y, 4);
        hash = (hash ^ b) * 0x100000001b3u;
    }
    printf("0x%016llx\n", (unsigned long long) hash);
    return 0;
}
