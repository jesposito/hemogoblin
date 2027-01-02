# Choosing between hemogoblin, llama.cpp, Ollama, llama-swap and vLLM

Choose according to what needs to share your machine. hemogoblin serves GGUF directly and can keep parts of idle models on one card. Its optional manager handles separate model-server processes.

## What each server does

| Project | What runs the model | How it handles more than one workload |
|---|---|---|
| hemogoblin | Its own GGUF engine, or an external backend behind the manager | Keeps models together when they fit. Its manager can hand the card between processes. |
| llama.cpp | Its own GGUF engine | Its router loads and unloads models by name. Parallel slots can reuse prompt prefixes. |
| Ollama | Its model runners support GGUF | Keeps multiple models loaded when memory allows. Each request can set how long its model stays. |
| llama-swap | Starts and proxies other model servers | Groups control which backends may stay loaded together and which are exclusive. |
| vLLM | Runs a model per server, with limited GGUF support | Batches concurrent requests and can split one model across GPUs. |

[Feature matrix and implementation references](../../engine/PRIOR-ART.md)

## When to choose each one

| Choose | When it fits |
|---|---|
| hemogoblin | You switch between supported GGUF models on one card and want one small executable with an OpenAI-compatible endpoint. |
| llama.cpp | You rely on CPU inference. In our Qwen3 0.6B prompt test it read 413 tokens/s against hemogoblin's 104. |
| Ollama | You want its native API, several resident models or per-request keep-alive. |
| llama-swap | You have working backends and want model groups, request filters or a web UI to manage them. |
| vLLM | Your deployment needs tensor parallelism across GPUs or continuous batching with a scheduler for many concurrent requests. |

Only llama.cpp was timed head to head here. See the [measurements](../benchmarks.md) and [feature comparison with source references](../../engine/PRIOR-ART.md).
