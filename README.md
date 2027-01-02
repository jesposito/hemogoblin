<p align="center"><img src="docs/assets/liquid-goblin.webp" width="1000" alt="hemogoblin: a crouching goblin sculpted from glossy liquid blood, grinning at you, beside the name in dripping blood"></p>

<h1 align="center">Run local LLMs and switch models on one GPU</h1>

<p align="center"><strong>Give me your GGUFs. I’ll make room on the card.</strong></p>

<p align="center"><a href="#quick-start">Quick start</a> · <a href="#switch-between-gguf-models-on-one-rtx-3090">Switching</a> · <a href="docs/benchmarks.md">Benchmarks</a> · <a href="#supported-models">Models</a> · <a href="#guides">Guides</a></p>

hemogoblin is an OpenAI-compatible server for local GGUF files. Pick a model in your chat app or coding agent and the engine puts it on the card.

- **Switch in seconds.** From Qwen3.8 27B to the first word from Gemma 4 26B in 1.73 s with both files cached in RAM, or about 5 s when it has to read them from a fast NVMe drive.
- **Keep several models on one GPU.** Small models stay loaded together. Bigger ones take turns.
- **Give many agents one model.** Qwen3 4B can read the instructions they share once for the whole group.
- **Pick up a long chat.** When the previous turn is cached, the engine reads only the new tokens.
- **Use it from Claude Code.** The engine also answers Anthropic-style `/v1/messages` requests, with streaming and tool calls.
- **Run one small program.** The engine reads GGUF and serves requests without Python or the CUDA toolkit.

> [!WARNING]
> Tested on one Linux machine with one RTX 3090. The engine is new and Blood is pre-alpha.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/switch-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/switch-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/switch-dark.svg">
  <img src="docs/assets/switch-light.svg" width="1000" alt="Seconds to first word, hemogoblin vs llama.cpp: Qwen to Gemma 1.73 vs 3.01, Ornith to Gemma 1.85 vs 3.00, Muse to Inkling 1.97 vs 3.07, Gemma to Muse 1.74 vs 2.88.">
</picture></p>

These two files need about 33 GB of free RAM to stay cached. From disk, Gemma 4 12B took **3.18 s** to load and answer. llama.cpp took **3.05 s**. [All switching results](docs/benchmarks.md#switching-between-models)

## Quick start

On Linux with Git, Clang 16+ and Blood 0.0.29, start with a supported GGUF on the CPU. Replace the file path with yours.

```sh
git clone https://github.com/jesposito/hemogoblin
cd hemogoblin/engine
blood build server.main -o ./hemogoblin-server
./hemogoblin-server --port 49385 --threads 2 --context 512 small=/path/to/model.gguf
```

In a second terminal:

```sh
curl -sS http://127.0.0.1:49385/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"small","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":12}'
```

Need a model or the compiler? The [CPU walkthrough](docs/cpu-walkthrough.md) includes a 145 MB download, its checksum and a streaming request. To run on the GPU, add `--gpu` when you start the server. Add `--fast` too for the speed in the charts below: some files start at full precision without it.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/demo-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/demo-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/demo-dark.svg">
  <img src="docs/assets/demo-light.svg" width="1000" alt="CPU session on port 49386. Two local SmolLM2 135M models answer Paris and Rome.">
</picture></p>

The CPU session above switches between two quantizations of SmolLM2 135M. [Replay the two requests](docs/cpu-walkthrough.md#replay-the-terminal-demo).

## Switch between GGUF models on one RTX 3090

Give each file a name at startup. Choose that name in your next request to switch. Clients keep the same URL. When the model you want is already on the card, it can answer without loading the weights again.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/card-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/card-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/card-dark.svg">
  <img src="docs/assets/card-light.svg" width="1000" alt="One RTX 3090 with 24 GB: Qwen3 4B and Qwen3.5 9B stay together. Qwen3.8 27B and Gemma 4 26B take turns.">
</picture></p>

We asked Gemma 4 26B, running here on the card, for a greeting from a goblin who guards a graphics card:

> "Keep your greasy fingers off the silicon, or I'll fry your circuits!"

[Set up two models](docs/guides/switch-models.md) · [Manage external model servers](docs/manager.md)

## Reading and writing speed on Gemma 4 and Qwen

On the RTX 3090, Gemma 4 26B A4B read a 1,124-token prompt at 5,195 tokens/s and wrote at 152 tokens/s in fast mode. The gap depends on the model and the prompt.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/speed-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/speed-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-dark.svg">
  <img src="docs/assets/speed-light.svg" width="1000" alt="Gemma 4 26B reads 61% and writes 8% faster after 1,124 tokens, and 20% and 7% faster after 4,096. Qwen3.8 and Muse read long prompts 1% and 1.2% slower.">
</picture></p>

Qwen3.8 27B and Muse Glimmer 30B read long prompts about 1% slower than llama.cpp. On CPU, Qwen3 0.6B read 104 tokens/s against 413. [Full benchmarks and raw runs](docs/benchmarks.md)

## Run coding agents on one small model

Sixteen agents gave Qwen3 4B the same 2,000-token prefix and 50 tokens of their own. On one RTX 3090 in fast mode, the last agent got its first word in **0.55 s** with the prefix shared, down from **5.04 s** with sharing off in the same engine. [Swarm setup and exact-mode results](docs/guides/swarm.md)

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/swarm-mobile-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/swarm-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/swarm-dark.svg">
  <img src="docs/assets/swarm-light.svg" width="1000" alt="16 agents on one RTX 3090: last first word in 5.04 seconds with sharing off versus 0.55 seconds on, both hemogoblin.">
</picture></p>

## Guides

[Connect OpenCode](docs/guides/opencode.md) · [Connect Open WebUI](docs/guides/open-webui.md) · [Compare local model servers](docs/guides/compare.md)

## Supported models

These have run in this engine, from GGUF files. Other files of the same family may work. A file
with something the engine does not know is refused with a message that says what is missing.

| Model family | CPU | NVIDIA GPU | Fast mode |
|---|---|---|---|
| Gemma 4 12B and 26B, Muse Glimmer 1.5 30B | yes | yes | yes |
| Qwen3.5 9B, Ornith 1.5 9B, Qwen3.6, Qwen3.8 27B | yes | yes | yes |
| Qwen4 35B, plain or with looped layers | yes | yes | yes |
| Qwen3 4B | yes | yes | yes |
| Inkling 2 Mini | yes | yes | no |
| Dory 2 | yes | yes, several chats at once | yes |
| Nano hybrid mixture-of-experts | yes | yes, still being tuned | yes |
| LLaMA-style (SmolLM2, TinyLlama, Mistral) | yes | yes | yes |
| Qwen 2.5, Gemma 3, Phi-3 | yes | short tests | short tests |
| Llama 3.2 | yes | code written, not tested on a card | not tested |

## FAQ

**Which graphics cards have you tested?** One NVIDIA RTX 3090 with 24 GB on Linux.

**How much RAM do I need?** It depends on the GGUF files, context length and what fits on the card. The benchmark machine had 62 GB of system memory. Use the server’s [fit check](engine/server/README.md#what-fits) to see whether your models fit together or need to take turns.

**Can I use AMD or Intel graphics?** Neither has been tested. The CPU path works independently of the NVIDIA backend.

**Does it run on Windows?** Linux is the only platform tested so far.

**Is fast mode safe for repeatable answers?** Fast mode rounds intermediate values and can change the next token, even with greedy sampling. Use `--exact` when you need the engine’s full-precision path.

**How does this differ from llama-swap?** hemogoblin can run the weights itself. Its optional manager can also start external servers and check that GPU memory has come back before handing it to the next one. llama-swap offers model groups, filters and a web UI.

**Where do my chats go?** Prompts and replies go to the local server. It keeps chat history in memory. With learned filling enabled, it can write counts of expert-cache misses to disk. Your chat app, system swap or external logs may also keep data. [How to forget a conversation](engine/server/README.md)

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports with logs are as welcome as code.

## Credits

The proxy core follows the `llm-gateway` example that ships with [Blood](https://github.com/anomalyco/blood)
(MIT, Anomaly). The wordmark is set in DejaVu Sans Condensed Bold. The idea of a small router in
front of local model servers is llama-swap's.

The engine ports some code and tables from ggml and llama.cpp, exllamav3 and Arm Optimized
Routines. [`engine/THIRD_PARTY.md`](engine/THIRD_PARTY.md) lists every file, source and licence.

## Licence

[MIT](LICENSE).
