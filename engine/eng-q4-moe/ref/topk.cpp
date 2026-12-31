// Prints the front of ggml's CPU argsort (ggml-cpu/ops.cpp, ggml_compute_forward_argsort_f32,
// which build_moe_ffn reaches through ggml_argsort_top_k) for tie-heavy rows, as Blood literals
// for topk_tests.blood. Rows stay at 16 values or fewer, where libstdc++'s std::sort is a plain
// insertion sort. Build: g++ -O2 topk.cpp -o topk
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

static uint32_t state = 12345;
static uint32_t next() { state = state * 1664525u + 1013904223u; return state >> 16; }

static void emit(int n, int k, int levels) {
    std::vector<float> v(n);
    for (auto & x : v) x = (float) (next() % levels);
    std::vector<int32_t> tmp(n);
    for (int j = 0; j < n; j++) tmp[j] = j;
    const float * data = v.data();
    std::sort(tmp.begin(), tmp.end(), [data](int32_t a, int32_t b) { return data[a] > data[b]; });
    printf("    same([");
    for (int j = 0; j < n; j++) printf("%s%d.0", j ? ", " : "", (int) v[j]);
    printf("], [");
    for (int j = 0; j < k; j++) printf("%s%d", j ? ", " : "", tmp[j]);
    printf("])\n");
}

int main() {
    emit(4, 1, 2); emit(4, 4, 2); emit(5, 2, 1); emit(9, 3, 3);
    for (int i = 0; i < 6; i++) emit(16, 8, 2 + i % 3);
    for (int i = 0; i < 4; i++) emit(16, 7, 3);
    for (int i = 0; i < 4; i++) emit(8, 2, 2 + i);
    for (int i = 0; i < 4; i++) emit(12, 8, 2 + i);
}
