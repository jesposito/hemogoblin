// Greedy draft chain on the synthetic tiny.gguf, using stock llama.cpp 4066b9d.
#include "llama.h"
#include <algorithm>
#include <array>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mtp = true;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_embd_out(model) != 256 ||
        llama_vocab_n_tokens(llama_model_get_vocab(model)) != 260) return 2;
    auto params = llama_context_default_params();
    params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    params.n_ctx = 512;
    params.n_batch = params.n_ubatch = 64;
    params.n_threads = params.n_threads_batch = 1;
    params.offload_kqv = params.op_offload = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = params.type_v = GGML_TYPE_F32;
    auto *ctx = llama_init_from_model(model, params);
    if (!ctx) return 3;
    llama_set_embeddings_nextn(ctx, true, true);
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch) return 4;
    llama_token id = 257;
    std::array<float,256> hidden{};
    for (llama_pos pos = 0; pos < 16; ++pos) {
        llama_batch_ext_clear(batch);
        if (llama_batch_ext_add_token(batch, 0, id) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &pos) ||
            !llama_batch_ext_set_embd_state(batch, 0, {hidden.data(), 1, 256}) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return 5;
        auto *row = llama_get_logits_ith(ctx, 0);
        auto *next = llama_get_embeddings_nextn_ith(ctx, 0);
        if (!row || !next) return 6;
        id = std::max_element(row, row + 260) - row;
        std::copy_n(next, hidden.size(), hidden.begin());
        std::cout << id << (pos == 15 ? "\n" : ", ");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
