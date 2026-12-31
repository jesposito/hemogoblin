#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t b(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    int heads[3] = {64, 128, 32}; float bases[3] = {10000.0f, 100000.0f, 1000000.0f};
    for (int h = 0; h < 3; h++) for (int k = 0; k < 3; k++) printf("0x%08x, ", b(powf(bases[k], -2.0f / heads[h])));
    printf("\n");
    int sizes[2] = {4000, 40000};
    for (int z = 0; z < 2; z++) { uint64_t x = 0xcbf29ce484222325ULL; long n = 0;
        for (int h = 0; h < 3; h++) for (int k = 0; k < 3; k++) { float step = powf(bases[k], -2.0f / heads[h]);
            for (int pos = 0; pos < sizes[z]; pos++) { float th = (float) pos;
                for (int i = 0; i < heads[h] / 2; i++) { float v[4] = { sinf(th), cosf(th), sinf(-th), cosf(-th) };
                    for (int j = 0; j < 4; j++) x = (x ^ b(v[j])) * 0x100000001b3ULL;
                    n++; th *= step; } } }
        printf("%d positions, %ld angles: 0x%016llx\n", sizes[z], n, (unsigned long long) x); }
}
