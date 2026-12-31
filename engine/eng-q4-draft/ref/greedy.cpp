// Target-only greedy continuation of the synthetic Qwen4Exp oracle prompt.
#include "llama.h"
#include <algorithm>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 260) return 2;
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = params.n_ubatch = 64;
    params.n_threads = params.n_threads_batch = 1;
    params.offload_kqv = params.op_offload = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = params.type_v = GGML_TYPE_F32;
    auto *ctx = llama_init_from_model(model, params);
    if (!ctx) return 3;
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch) return 4;
    std::ifstream prompt(argv[2]);
    llama_token id;
    llama_pos pos = 0;
    auto add = [&]() {
        const int i = llama_batch_ext_add_token(batch, 0, id);
        return i >= 0 && llama_batch_ext_set_pos(batch, i, &pos)
            && llama_batch_ext_set_output_logits(batch, i, true);
    };
    while (prompt >> id) {
        if (!add()) return 5;
        ++pos;
    }
    if (!pos) return 6;
    for (int step = 0; step < 64; ++step) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 7;
        auto *row = llama_get_logits_ith(ctx, -1);
        if (!row) return 8;
        id = std::max_element(row, row + 260) - row;
        std::cout << id << (step == 63 ? "\n" : ", ");
        llama_batch_ext_clear(batch);
        if (!add()) return 9;
        ++pos;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
