#include "chat.h"
#include "llama.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using Json = nlohmann::ordered_json;

int main() try {
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file("vocab.gguf", params), llama_model_free);
    if (!model) throw std::runtime_error("vocabulary load failed");
    const auto *v = llama_model_get_vocab(model.get());
    if (llama_vocab_n_tokens(v) != 248320 || llama_vocab_eos(v) != 248046 ||
        llama_vocab_get_add_bos(v) || llama_vocab_get_add_eos(v))
        throw std::runtime_error("unexpected Qwen4 vocabulary settings");

    Json result;
    std::ifstream in("cases.json");
    auto cases = Json::parse(in);
    for (auto &text : cases.at("texts").get<std::vector<std::string>>()) {
        for (bool special : {false, true}) {
            std::vector<llama_token> ids(text.size() + 16);
            int n = llama_tokenize(v, text.data(), text.size(), ids.data(), ids.size(), true, special);
            if (n < 0) throw std::runtime_error("tokenize failed");
            ids.resize(n);
            std::string decoded(text.size() * 3 + 128, ' ');
            int size = llama_detokenize(v, ids.data(), ids.size(), decoded.data(), decoded.size(), false, true);
            if (size < 0) throw std::runtime_error("detokenize failed");
            decoded.resize(size);
            if (decoded != text) throw std::runtime_error("reference round trip mismatch");
            result["tokens"].push_back({{"text",text},{"special",special},{"ids",ids}});
        }
    }
    std::ofstream("tokens.json") << result["tokens"].dump(2) << '\n';
    auto tmpls = common_chat_templates_init(model.get(), "");
    for (bool generate : {false, true}) {
        for (bool thinking : {false, true}) {
            for (bool tools : {false, true}) {
                common_chat_templates_inputs input;
                input.enable_thinking = thinking;
                input.add_generation_prompt = generate;
                for (auto &m : cases.at("messages")) {
                    input.messages.push_back({m.at("role"), m.at("content")});
                }
                if (tools) {
                    for (auto &tool : cases.at("tools")) {
                        auto &f = tool.at("function");
                        input.tools.push_back({f.at("name"), f.at("description"), f.at("parameters").dump()});
                    }
                }
                auto output = common_chat_templates_apply(tmpls.get(), input);
                result["prompts"].push_back({{"generate",generate},{"thinking",thinking},
                                              {"tools",tools},{"expected",output.prompt.str()}});
            }
        }
    }
    std::ofstream out("prompts.json");
    out << result["prompts"].dump(2) << '\n';
    if (!out) throw std::runtime_error("failed to write prompts");
    std::cout << result["tokens"].size() << " token cases, " << result["prompts"].size() << " chat cases\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
