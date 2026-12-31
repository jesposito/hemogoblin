// Writes ref_chat.txt: the token ids llama.cpp gives the model's own chat template (Jinja) for
// one user message, with the reply prompt added: chat MODEL MESSAGE OUTDIR. Link against a CPU
// build of llama.cpp and its common library.
#include "chat.h"
#include "common.h"
#include "llama.h"
#include <cstdio>
#include <string>
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto tmpls = common_chat_templates_init(model, "");
    common_chat_templates_inputs in;
    common_chat_msg msg;
    msg.role = "user";
    msg.content = argv[2];
    in.messages.push_back(msg);
    in.add_generation_prompt = true;
    in.use_jinja = true;
    std::string prompt = common_chat_templates_apply(tmpls.get(), in).prompt;
    fprintf(stderr, "PROMPT<<%s>>\n", prompt.c_str());
    FILE *f = fopen((std::string(argv[3]) + "/ref_chat.txt").c_str(), "w");
    for (llama_token t : common_tokenize(llama_model_get_vocab(model), prompt, true, true)) fprintf(f, "%d ", t);
    fprintf(f, "\n");
    fclose(f);
    return 0;
}
