// Writes ref_tokens.txt and ref_logits.f32: dump MODEL PROMPT OUTDIR [3 [x]]. "3" selects an F32 KV
// cache and a fifth argument turns flash attention off. Link against a CPU build of llama.cpp.
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab *vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256; if (argc > 5) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; if (argc > 4 && argv[4][0] == '3') { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; } cp.n_batch = 256; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context *ctx = llama_init_from_model(model, cp);
    std::string prompt = argv[2];
    std::vector<llama_token> toks(64);
    int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), toks.size(), true, true);
    toks.resize(n);
    int nv = llama_vocab_n_tokens(vocab);
    FILE *ft = fopen((std::string(argv[3]) + "/ref_tokens.txt").c_str(), "w");
    FILE *fl = fopen((std::string(argv[3]) + "/ref_logits.f32").c_str(), "wb");
    for (int t : toks) fprintf(ft, "%d ", t);
    fprintf(ft, "\n");
    if (llama_decode(ctx, llama_batch_get_one(toks.data(), toks.size()))) return 1;
    for (int i = 0; i < 32; i++) {
        const float *lg = llama_get_logits_ith(ctx, -1);
        if (i == 0 || i == 31) fwrite(lg, sizeof(float), nv, fl);
        int best = 0;
        for (int j = 1; j < nv; j++) if (lg[j] > lg[best]) best = j;
        fprintf(ft, "%d ", best);
        llama_token b = best;
        if (i < 31 && llama_decode(ctx, llama_batch_get_one(&b, 1))) return 1;
    }
    fprintf(ft, "\n");
    fclose(ft); fclose(fl);
    return 0;
}
