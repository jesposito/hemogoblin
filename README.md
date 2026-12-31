<div align="center">

<img src="docs/assets/hemogoblin.svg" alt="hemogoblin" width="560">

**A local model server written from the ground up in [Blood](https://blood-lang.org).**
**One greedy little goblin that wants to run any model on your GPU, and swap between them fast.**

</div>

> [!WARNING]
> This is new, and so far it has run on exactly one machine (Linux, one RTX 3090). Blood itself is
> pre-alpha. Read [Status](#status) before you trust it with anything you care about.

Running models at home usually means one program for this model, another for that one, and a long
wait whenever you change your mind. hemogoblin aims to be one server for all of them. The repo has
two parts:

| Part | What it is | State |
|---|---|---|
| **The engine**, in [`engine/`](engine) | Loads model files and runs them itself, on the CPU or an NVIDIA card. File readers, tokenizers, maths, GPU driver and HTTP server are all in this repo. | In development. It runs real models. You build it from source, and the list of supported models is short. |
| **The manager**, in this folder | Sits in front of model servers you already have, such as llama.cpp or vLLM, and makes sure only one holds the GPU at a time. | Works today and is in daily use on one machine. |

The plan is for the engine to take over the manager's job. Until then, the manager lets you use the
servers you already trust.

## The engine

- **Fast switching is the point.** Every model you name stays mapped, and models share one GPU
  session. A model that is still on the card answers without a reload, and dropping one costs
  almost nothing.
- **Exact by default.** A faster mode rounds the way llama.cpp's GPU code does and can change a word
  here and there. It is off unless you ask for it.
- **Checked against other engines.** Model packages are tested against reference output, mostly from
  llama.cpp. On the CPU, seven of the 14 small files in [the test table](engine/ZOO.md) match
  llama.cpp bit for bit in the mode that copies its rounding, with llama.cpp's weight repacking
  turned off. The table lists the ones that do not.
- **OpenAI-style HTTP,** with streaming, stop strings, JSON output through a grammar, and prompt
  reuse between turns.

What runs today:

| Model family | CPU | NVIDIA GPU |
|---|---|---|
| LLaMA-style (SmolLM2, TinyLlama, Mistral) | yes | yes |
| Llama 3.2 | yes | code written, not yet tested on a card |
| Qwen 2.5, Qwen 3, Phi-3, Gemma 3 | yes | not yet |
| Qwen3.6 | yes | yes |
| Qwen4, with optional looped layers | yes | yes |
| Nano hybrid mixture-of-experts | yes | yes, in tests; still being tuned |

Measured on one RTX 3090. These are single runs or medians of a few, on short prompts:

| | hemogoblin engine | Compared with |
|---|---|---|
| SmolLM2 1.7B Q4_K_M, writing | 167 tokens/s exact, 223 fast | llama.cpp 277 |
| SmolLM2 1.7B Q4_K_M, reading a prompt | 1,705 tokens/s exact, 6,020 fast | llama.cpp 11,708 |
| SmolLM2 1.7B, loading onto the card | 0.3 s from disk, 0.14 s from memory | not compared |
| Nine small models loaded at once | 2,158 MiB | 4,232 MiB as separate llama.cpp processes |

So on small models llama.cpp is still faster, and closing that gap is most of the current work.

To build it and try it with your own GGUF file, see [`engine/README.md`](engine/README.md).

## The manager

A request names a model. If that model is loaded, the request goes straight through. If another
model holds the GPU, the manager stops it, checks the memory really came back, starts the one you
asked for and then sends your request. Your clients only ever talk to one address.

It was built for a machine with one 24 GB card and two jobs for it: a small, fast model that answers
a voice assistant, and a big, slow one for coding agents. They could not both fit, and the two tools
that used to load them did not know about each other, so every so often both loaded at once and the
machine fell into swap. The manager exists so that cannot happen.

### What it does

- **One owner for the GPU.** Every model server is started and stopped by the same process, under
  one lock, so two swaps never overlap.
- **A checked handoff.** After stopping a model, hemogoblin asks `nvidia-smi` how much memory is
  free and will not start the next model until there is enough. If something outside its control is
  holding the card, the request gets a clear `503` instead of a machine in swap.
- **Any server that speaks HTTP.** A model is a command line, an address and a health path. llama.cpp
  `llama-server`, vLLM, a wrapper script, an engine you wrote yourself: if it answers
  `/v1/chat/completions` (or `/v1/messages`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`),
  it works.
- **Requests pass through untouched.** The body is forwarded byte for byte, so sampler settings,
  thinking budgets, tools and anything else your client sends still reach the model. Replies stream
  back as they are produced.
- **Priorities you can reason about.** Each model has two numbers. `drain_s` is how long a request
  for it will wait for a busy holder before evicting it. `linger_s` is how long a model keeps the
  GPU after its last request. A voice model gets a short `drain_s` and a long `linger_s`: it takes
  the card quickly and keeps it for the length of a conversation.
- **A home model.** Name one model as `home` and it loads at start and comes back whenever the GPU
  has sat empty, so the thing you want instantly is warm by default. Leave it empty and nothing
  loads until it is asked for. `POST /home` changes it while hemogoblin runs.
- **Idle unload.** `ttl_s` unloads a model nobody has used for a while.
- **Aliases.** One model, many names, for clients with hard-coded model ids.

### How a swap goes

```
request for "coder"                 GPU holds "voice"
        |
        v
  is "voice" answering, or inside its linger?  -- yes --> wait (up to coder's drain_s)
        | no, or patience ran out
        v
  SIGTERM "voice", wait stop_s, kill what is left of its process group
        v
  nvidia-smi: is needs_free_mib free yet?      -- no, after vram_wait_s --> 503
        | yes
        v
  start "coder", poll its health path          -- not healthy by start_s --> 503
        | 200
        v
  forward the request, stream the reply
```

### Quick start

You need [Blood](https://blood-lang.org) 0.0.28 and Clang 16 or newer to build, and `nvidia-smi` on
`PATH` at run time if you use the memory check.

```sh
git clone https://github.com/jesposito/hemogoblin
cd hemogoblin
blood test
blood build -o hemogoblin
./hemogoblin examples/two-brains.json
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8091/v1` and use the model names from
your config:

```sh
curl -N http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "coder", "stream": true, "messages": [{"role": "user", "content": "hello"}]}'
```

To keep it running, copy [examples/hemogoblin.service](examples/hemogoblin.service) to
`~/.config/systemd/user/` and `systemctl --user enable --now hemogoblin`.

## Configuration

One JSON file. Every field is required. See [examples/two-brains.json](examples/two-brains.json).

| Field | Meaning |
|---|---|
| `listen`, `port` | IPv4 address and port to serve on. |
| `home` | Model to load at start and to bring back to an empty GPU. `""` for none. |
| `home_after_s` | How long the GPU must sit empty before the home model returns. |
| `vram_wait_s` | Longest wait for a stopped model's memory to be returned. |
| `models` | The model servers, below. |

| Model field | Meaning |
|---|---|
| `name`, `aliases` | The ids a request's `model` field may use. |
| `program`, `args`, `cwd` | The command that starts the server. No shell is involved. To set environment variables, use `/usr/bin/env` as the program. |
| `upstream` | `http://host:port` the server listens on. You choose the port and pass it in `args`. |
| `health` | Path that returns `200` once the model is loaded, such as `/health`. |
| `needs_free_mib` | Free GPU memory required before starting. `0` skips the check. |
| `start_s` | Longest wait for `health` to turn `200`. |
| `stop_s` | Grace after SIGTERM before the process group is killed. |
| `ttl_s` | Unload after this long idle. `0` never unloads. The home model is never unloaded for idleness. |
| `drain_s` | Patience: how long a request for this model waits for another model before evicting it. |
| `linger_s` | Grip: how long after its last request this model resists eviction. |

Set `needs_free_mib` from what you observe. Load the model alone, read its usage from `nvidia-smi`
and add a little. Real cards, drivers and desktops differ, so this is a number to tune, not one to
calculate.

### Endpoints

| Route | What it does |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/embeddings`, `/v1/responses` | Loads the model the body names, then proxies. |
| `GET /v1/models` | Every name and alias in the config. |
| `GET /running` | What is loaded or starting, how many requests are streaming, seconds idle, and the home model. |
| `POST /home` | Chooses the model that loads itself into an empty GPU: `{"model": "coder"}` for on, `{"model": ""}` for off. Lasts until hemogoblin restarts, then the config decides again. |
| `GET /unload` | Empties the GPU now. The home model returns after `home_after_s`. |
| `GET /health` | `200 ok` when hemogoblin itself is up. |

## Status

This section is about the manager. For the engine, the README in each folder says what was tested.

What has been tested, and how:

- **Decision rules** (who waits, who is evicted, when the home model returns): unit tests, `blood test`.
- **Swapping, eviction of a busy stream, linger, idle unload, home return, a 75 s model load, a 70 s
  silent reply and a stream with 65 s gaps:** exercised against fake model servers that record
  whether two were ever alive at once. None were.
- **Real hardware:** one machine, Linux, one RTX 3090, swapping between a llama.cpp `llama-server`
  and a second engine, driven by a coding agent and a voice assistant at the same time.

What is not there yet:

- **No authentication.** Bind to `127.0.0.1` or a network you trust. Anyone who can reach the port
  can load and unload models.
- **One model at a time**, even when two small ones would fit together.
- **NVIDIA only** for the memory check (`needs_free_mib: 0` turns it off for other cards).
- **Linux only** in practice. Nothing else has been tried.
- **A killed stream is not retried.** When a higher-priority model evicts a busy one, that client's
  request ends early and the client must send it again.
- No request rewriting, metrics, web UI or per-request keep-alive.

## How it compares

[llama-swap](https://github.com/mostlygeek/llama-swap) is the mature tool for this job and
hemogoblin's `aliases`, `ttl` and `/running` follow its lead. Use llama-swap if you want groups of
models loaded together, request filters, a web UI or Docker support today. hemogoblin's reasons to
exist are the checked handoff (it measures free memory instead of assuming the old model is gone),
the patience and grip rules for sharing one card between an interactive model and a batch one, and
the home model.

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
