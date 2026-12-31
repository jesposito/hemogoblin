// Benchmark-only adapter. Use the same IDs and timing boundaries as smol_tests.blood.
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;

static std::vector<llama_token> read_line(std::istream &in, size_t count) {
    std::string line;
    std::getline(in, line);
    std::istringstream ids(line);
    std::vector<llama_token> tokens;
    llama_token id;
    while (ids >> id) tokens.push_back(id);
    if (tokens.empty() || tokens.size() > 481 || (count && tokens.size() != count)) std::exit(2);
    return tokens;
}

static float *eval(llama_context *ctx, llama_token *ids, int n) {
    if (llama_decode(ctx, llama_batch_get_one(ids, n))) std::exit(3);
    auto *row = llama_get_logits_ith(ctx, -1); // waits for the last row
    if (!row) std::exit(4);
    return row;
}

static double rate(Clock::time_point start, int n) {
    return n / std::chrono::duration<double>(Clock::now() - start).count();
}

static void sample_memory() {
    auto *rows = popen("nvidia-smi --query-compute-apps=pid,used_gpu_memory "
                       "--format=csv,noheader,nounits", "r");
    if (!rows) return;
    char line[128];
    int pid, mib;
    while (std::fgets(line, sizeof(line), rows)) {
        if (std::sscanf(line, "%d, %d", &pid, &mib) == 2 && pid == getpid())
            std::printf("GPU process %d MiB\n", mib);
    }
    pclose(rows);
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 2;
    std::ifstream input(argv[2]);
    auto prompt = read_line(input, 0);
    auto fixture = read_line(input, 32);
    std::vector<llama_token> batch(512);
    for (size_t i = 0; i < batch.size(); ++i) batch[i] = fixture[i % fixture.size()];

    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 1;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto options = llama_context_default_params();
    options.n_ctx = options.n_batch = options.n_ubatch = 512;
    options.n_threads = options.n_threads_batch = 2;
    auto *ctx = llama_init_from_model(model, options);
    if (!ctx) return 1;
    auto greedy = [vocab](float *p) { return llama_token(std::max_element(p, p + vocab) - p); };
    // Fixed prompts chosen before measuring drift. Export every logit row so
    // comparisons can follow the same prefix even after a close argmax.
    if (argc == 4) {
        const std::string base = argv[3];
        std::ofstream manifest(base + ".txt");
        std::ofstream logits(base + ".f32", std::ios::binary);
        auto save = [&](std::vector<llama_token> seq) {
            llama_memory_clear(llama_get_memory(ctx), false);
            auto *row = eval(ctx, seq.data(), int(seq.size()));
            for (auto id : seq) manifest << id << ' ';
            manifest << '\n';
            for (int i = 0; i < 32; ++i) {
                auto next = greedy(row);
                logits.write(reinterpret_cast<const char *>(row), vocab * sizeof(float));
                manifest << next << ' ';
                if (i < 31) row = eval(ctx, &next, 1);
            }
            manifest << '\n';
        };
        save(prompt);
        for (const std::string text : {
                 "The first ten prime numbers are",
                 "Write a Python function to compute the nth Fibonacci number. Include a docstring, handle zero and negative inputs, and give an example.\n\n```python\n",
                 "In this experiment we measure the time it takes to boil a litre of water at different altitudes. Explain why the boiling point changes with altitude and how this affects the design of the experiment. Include an example of a control variable, explain how to measure it, then describe what you expect to observe.\n\n"}) {
            std::vector<llama_token> ids(480);
            int n = llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(),
                                   ids.data(), ids.size(), false, false);
            if (n <= 0) return 5;
            ids.resize(n);
            save(ids);
        }
        llama_memory_clear(llama_get_memory(ctx), false);
        auto *row = eval(ctx, batch.data(), 512);
        logits.write(reinterpret_cast<const char *>(row), vocab * sizeof(float));
        if (!manifest || !logits) return 6;
    }
    for (int trial = 0; trial < 3; ++trial) {
        llama_memory_clear(llama_get_memory(ctx), false);
        auto *row = eval(ctx, prompt.data(), int(prompt.size()));
        llama_token ids[32];
        auto start = Clock::now();
        for (int i = 0; i < 31; ++i) {
            ids[i] = greedy(row);
            row = eval(ctx, &ids[i], 1);
        }
        double speed = rate(start, 31);
        ids[31] = greedy(row);
        std::printf("decode %.2f tokens/s, ids", speed);
        for (auto id : ids) std::printf(" %d", id);
        std::puts("");
    }
    llama_memory_clear(llama_get_memory(ctx), false);
    eval(ctx, batch.data(), 257);
    eval(ctx, batch.data() + 257, 255);
    for (int trial = 0; trial < 3; ++trial) {
        llama_memory_clear(llama_get_memory(ctx), false);
        auto start = Clock::now();
        eval(ctx, batch.data(), 512);
        std::printf("prefill %.2f tokens/s\n", rate(start, 512));
    }
    sample_memory();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
