# The hemogoblin engine

A model server written from the ground up in [Blood](https://blood-lang.org). It reads GGUF files,
runs them on the CPU or an NVIDIA GPU, and answers OpenAI-style HTTP requests. There is no Python
and no llama.cpp process behind it. Some GPU kernels and number tables are ported from open-source
projects, which are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

This is in development. It has run on one machine: Linux, an Intel i9-10850K and an RTX 3090.

## Build it

For one walkthrough from download to first answer, use the [quick start](../README.md#quick-start).

You need Blood 0.0.29 and Clang 16 or newer. The GPU path also needs an NVIDIA driver. The compiled
GPU code is in the repo, so you do not need the CUDA toolkit.

```sh
cd engine
blood build engine_cli.main -o ./hemogoblin-cli
blood build server.main -o ./hemogoblin-server
```

Ask one question from the command line, on the CPU:

```sh
./hemogoblin-cli MODEL.gguf --chat "What is the capital of France?"
```

Or start the server. It listens on `127.0.0.1` only, and has no authentication:

```sh
./hemogoblin-server --port 8095 small=MODEL.gguf other=ANOTHER.gguf
curl -N http://127.0.0.1:8095/v1/chat/completions \
    -d '{"model":"small","messages":[{"role":"user","content":"hello"}],"max_tokens":32,"stream":true}'
```

Add `--gpu` to use the card. A model the GPU path does not support is refused with an error.
The server picks how long a chat may get so that it fits your card; set `--context` to choose
yourself. A larger `--context` takes more card memory. Fast mode is on. It rounds a little, as
llama.cpp does, so some answers are worded differently. Use `--exact` for full precision. All the
flags are in
[server/README.md](server/README.md).

## Find your way around

| Folder | What it does |
|---|---|
| `server`, `engine-cli`, `engine` | The HTTP server, the command line, and the generate loop they share |
| `eng-model`, `eng-slots`, `eng-api`, `eng-grammar` | Picks the right decoder for a file, reuses earlier prompts, reads and writes requests, keeps output inside a grammar |
| `eng-weights`, `eng-quant`, `eng-safetensors`, `eng-tokens` | GGUF and safetensors files, compressed number formats, tokenizers and chat templates |
| `eng-forward` | The CPU decoder for LLaMA-style models, Qwen 2.5, Qwen 3, Phi-3 and Gemma 3 |
| `eng-gpu` | The NVIDIA driver layer and its kernels |
| `eng-load`, `eng-stage`, `eng-routing` | Fast loading from disk, load order, and expert-routing traces |
| `eng-gemma4` | Gemma 4 and Muse Glimmer |
| `eng-inkling` | Inkling 2 |
| `eng-dory` | Dory 2, several chats in one step on the processor or the card |
| `eng-tier` | Keeps experts in memory when they do not all fit on the card |
| `eng-q35` | Qwen3.5, Qwen3.6, Qwen3.8 and Ornith |
| `eng-q4*` | Qwen4, one package per part, with `-gpu` twins |
| `eng-nano*` | The Nano hybrid mixture-of-experts model, laid out the same way |
| `eng-vulkan` | An early experiment towards cards that are not NVIDIA |

## Test it

```sh
blood check .
blood lint .
blood test .
```

Tests that need a real model, a GPU or a reference file you do not have are skipped and say why.
GPU tests run only with `HEMO_GPU_TEST=1`, so nothing touches your card by accident.

## Notes worth reading

- [FAST-LOAD.md](FAST-LOAD.md): what limits loading speed, with measurements
- [PRIOR-ART.md](PRIOR-ART.md): what other engines do, and what we took from them
- [ZOO.md](ZOO.md): each small public model we test, compared with llama.cpp
