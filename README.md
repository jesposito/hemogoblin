<div align="center">

<img src="docs/assets/hemogoblin.svg" alt="hemogoblin" width="560">

# Run local LLMs on one GPU, and switch between them fast

**A local model server written from the ground up in [Blood](https://blood-lang.org).**
**One greedy little goblin that wants to run any GGUF model on your GPU, and swap between them in seconds.**

[Quick start](#quick-start) · [Switching speed](#how-fast-is-switching) · [Benchmarks](docs/benchmarks.md) · [Supported models](#supported-models) · [The manager](#the-manager)

</div>

> [!WARNING]
> This is new, and so far it has run on exactly one machine (Linux, one RTX 3090). Blood itself is
> pre-alpha. Read [Status](#status) before you trust it with anything you care about.

Running models at home usually means one program for this model, another for that one, and a long
wait whenever you change your mind. hemogoblin is one server for all of them. It reads GGUF files,
runs them on an NVIDIA card or the CPU, and answers OpenAI-style requests, so chat apps and coding
agents can use it.

- **Fast model switching.** Every model you name stays ready, and the one you ask for moves onto the
  card. With the files already in memory, large models took about 1 to 2 seconds to their first word.
- **Fast reading and writing.** In fast mode, every model we raced on the card writes level with
  llama.cpp or faster. Most read faster too, up to 61% on Gemma 4 26B. Two are about 1% behind on
  long prompts. The [benchmarks](docs/benchmarks.md) show the wins and the losses.
- **Fast by default, exact when you want it.** Fast mode rounds a little, as llama.cpp does, and can
  change a word. `--exact` gives full precision, more slowly.
- **Several models on one card.** Small ones stay loaded together. Big ones take turns, and an idle
  model can lend part of its space.
- **Long chats pick up where they were.** Your next message reads only what is new.

The repo has two parts:

| Part | What it is | State |
|---|---|---|
| **The engine**, in [`engine/`](engine) | Loads model files and runs them itself. File readers, tokenizers, maths, GPU driver layer and HTTP server are all in this repo. | In development, and running real models. |
| **The manager**, in this folder | Sits in front of model servers you already have, such as llama.cpp or vLLM, and makes sure only one holds the GPU at a time. | Works today. |

## How fast is switching?

Seconds until the first word after changing models, on one RTX 3090. This is the first switch, so all
of the new model has to load. The files were already in memory.

| Switch to | From | hemogoblin | llama.cpp at its best |
|---|---|---|---|
| Gemma 4 26B | Qwen3.8 27B | 🟢 **1.73 s** | 3.01 s |
| Gemma 4 26B | Ornith 1.5 9B | 🟢 **1.85 s** | 3.00 s |
| Inkling 2 Mini | Muse Glimmer 1.5 30B | 🟢 **1.97 s** | 3.07 s |
| Muse Glimmer 1.5 30B | Gemma 4 12B | 🟢 **1.74 s** | 2.88 s |

When the files still have to come off the drive, the gap is smaller. "Its best" is the fastest of three
loading modes in llama.cpp b13707, measured through its own model router. The
[full table](docs/benchmarks.md#switching-between-models) has cold starts, later switches and
llama.cpp's defaults.

## How fast is it?

Our fast mode against llama.cpp b13707, at whichever of two settings was faster for each number.
Short is 1,124 tokens, long is 4,096.
🟢 hemogoblin is faster, 🔴 slower, ⚪ level (under 1% apart).

| Model | Reading, short prompt | Reading, long prompt | Writing, short prompt | Writing, long prompt |
|---|---|---|---|---|
| Qwen3 4B | 🟢 +1.9% | ⚪ level | 🟢 +3% | ⚪ level |
| Qwen3.5 9B | 🟢 +14% | 🟢 +1.1% | ⚪ level | ⚪ level |
| Ornith 1.5 9B | 🟢 +13% | 🟢 +1.8% | ⚪ level | ⚪ level |
| Gemma 4 12B | 🟢 +46% | 🟢 +11% | 🟢 +4% | 🟢 +3% |
| Gemma 4 26B A4B | 🟢 +61% | 🟢 +20% | 🟢 +8% | 🟢 +7% |
| Qwen3.8 27B | 🟢 +9% | 🔴 -1.0% | ⚪ level | ⚪ level |
| Muse Glimmer 1.5 30B | ⚪ level | 🔴 -1.2% | 🟢 +2.0% | 🟢 +1.2% |
| Qwen4 35B A3B, 3 loops \* | 🟢 +34% | 🟢 +26% | 🟢 +21% | 🟢 +18% |

One RTX 3090, 1 January 2027, middle of three runs. The card's driver still held back its tensor cores
that day, for both programs. We have not repeated these races since that limit was lifted.
\* Against a llama.cpp build patched for looped layers.
[All the numbers](docs/benchmarks.md), including every single run.

## Quick start

Try one small model on the CPU first. You can run the same server on an NVIDIA card afterwards.
The manager is optional. Nothing here needs llama.cpp or Python.

### Build from source

Use Linux with Git, curl, Clang 16 or newer and [Blood](https://blood-lang.org) 0.0.29.
If you need Blood, download and read its [installer](https://github.com/anomalyco/blood/blob/v0.0.29/tools/install/install.sh)
before running it. The version argument selects the compiler.

```sh
curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/v0.0.29/tools/install/install.sh -o install-blood.sh
sh install-blood.sh --version 0.0.29
export PATH="$HOME/.blood/bin:$PATH"
```

Check the versions, then build all three programs. The first build downloads packages listed
in the two lockfiles.

```sh
blood --version
clang --version
git clone https://github.com/jesposito/hemogoblin
cd hemogoblin
blood test
blood build -o hemogoblin
(
  cd engine &&
  blood build engine_cli.main -o ./hemogoblin-cli &&
  blood build server.main -o ./hemogoblin-server
)
```

### Ask one question

Stay in the top folder. Download [SmolLM2 135M Instruct, Q8_0](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF),
about 145 MB, and check the file.

```sh
mkdir -p engine/models
MODEL=engine/models/SmolLM2-135M-Instruct-Q8_0.gguf
curl -fL -o "$MODEL" "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf"
printf '%s  %s\n' 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83 "$MODEL" | sha256sum -c -
```

If the checksum says `OK`, ask a question.

```sh
./engine/hemogoblin-cli "$MODEL" --chat "What is the capital of France?" --threads 2 --max-tokens 12
```

In our CPU test the answer began “The capital of France is Paris.” We stopped after 12 tokens,
partway through the next sentence.

### Serve the same model

In the same terminal, give the model the name `small`. Leave this command running.

```sh
./engine/hemogoblin-server --port 49385 --threads 2 --context 512 "small=$MODEL"
```

When the server prints `127.0.0.1:49385`, open a second terminal and ask the same question.

```sh
ask_small() {
  curl -sS -N -i "http://127.0.0.1:$1/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"small","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":12,"stream":true}'
}
curl -fsS http://127.0.0.1:49385/v1/models
ask_small 49385
```

Look for `small` in the list, then HTTP 200, `X-Engine-Device: cpu`, the answer in pieces
and `[DONE]`. You can now point a client at `http://127.0.0.1:49385/v1` and choose `small`.
Keep both terminals open for the next examples. If port 49385 is taken, choose a free one
and change it in the requests and in both places in the manager config.

### Try an NVIDIA card

Skip this step if you only want the CPU. You need an NVIDIA driver for the GPU. The compiled
kernels ship in the repo. See the
[driver notes](engine/eng-gpu/README.md) for the card, driver and models tested.

Stop the CPU server with Ctrl-C in the first terminal. Then run it again with `--gpu`.

```sh
./engine/hemogoblin-server --gpu --port 49385 --threads 2 --context 512 "small=$MODEL"
```

Run `ask_small 49385` again in the second terminal. Check for `X-Engine-Device: gpu`.
Fast mode, the one in the benchmarks, is on. Add `--exact` for full precision. `--context` covers the
prompt and the answer together. Leave it out and the server picks a length that fits your card.
To see what fits before you start, put `fit` in front: `./engine/hemogoblin-server fit "small=$MODEL"`.
If you get HTTP 503, check the reply and the first terminal for the reason. To go back to the
CPU, stop the server and leave out `--gpu`.

### Let the manager start the server

Stop the server with Ctrl-C first. In the top folder, start the manager with
[one engine on the CPU](examples/engine.json). The paths in this file are relative to that folder.

```sh
./hemogoblin examples/engine.json
```

The manager listens on port 49380. It starts the engine on port 49385 when you first ask for
`small`. In the second terminal, use the manager port.

```sh
curl -fsS http://127.0.0.1:49380/running
ask_small 49380
curl -fsS http://127.0.0.1:49380/running
```

The first list should be empty. After the answer you should see `small` marked `ready`.
Point clients at `http://127.0.0.1:49380/v1`. Ctrl-C in the first terminal stops both programs.

To run the engine on the GPU through the manager, copy the example, add `"--gpu"` to
`args` and [set the free memory check](#configuration) for your card. Start the manager
with your copy and check the device header again.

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

## The engine

- **Checked against other engines.** On the CPU, nine quantised files in [the test table](engine/ZOO.md)
  gave exactly the same numbers as llama.cpp on two test prompts, in the mode that copies its rounding
  and with llama.cpp's weight repacking turned off.
- **OpenAI-style HTTP,** with streaming, tool calls, reasoning, stop strings and JSON output through a
  grammar.
- **Easy to clear.** One request forgets a chat, a model's chats, or everything.
- **Settings per model** for sampling, fast mode, loading when the card is idle, and more. See the
  [server guide](engine/server/README.md).
- **No Python and no CUDA toolkit** needed to run it.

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

### Using other model servers

[The two-model example](examples/two-brains.json) starts two external llama.cpp servers in turn.
It needs your own `llama-server` and two GGUF files. Change the program and model paths, ports
and memory thresholds before you run it. The voice model loads at startup and holds the card for
45 seconds after use, so the first request for the coder may wait.

### Running as a user service

First check that a chat works in the foreground. Stop that manager before starting another.
The [example unit](examples/hemogoblin.service) expects the manager at
`~/.local/bin/hemogoblin` and your config at `~/.config/hemogoblin.json`. Install the manager
there and use absolute paths to the server and model in the config. The service can start in
a different folder. The manager passes arguments straight to the program, so `~` and `$HOME`
in JSON stay literal.

Copy the unit to `~/.config/systemd/user/`, creating the folder if needed. Run
`systemctl --user daemon-reload` and `systemctl --user enable --now hemogoblin`. Try the
same chat again. Check `journalctl --user -u hemogoblin` if it fails.
To stop it and turn off automatic startup, run `systemctl --user disable --now hemogoblin`.

## Configuration

One JSON file. Every field is required. See [one engine](examples/engine.json) or
[two external servers](examples/two-brains.json).

| Field | Meaning |
|---|---|
| `listen`, `port` | IPv4 address and port to serve on. |
| `home` | Model to load at start and to bring back to an empty GPU. `""` for none. |
| `home_after_s` | How long the GPU must sit empty before the home model returns. |
| `vram_wait_s` | Longest wait for a stopped model's memory to be returned. |
| `models` | The model servers, below. |

| Model field | Meaning |
|---|---|
| `name`, `aliases` | The ids a request's `model` field may use. The backend must accept each id because the manager forwards it unchanged. |
| `program`, `args`, `cwd` | The command that starts the server. No shell is involved. To set environment variables, use `/usr/bin/env` as the program. |
| `upstream` | The server address, such as `http://127.0.0.1:49385`. Use `localhost` or a numeric IP, the port from `args` and no trailing slash or path. |
| `health` | Path that returns `200` once the model is loaded, such as `/health`. If the model answers a request with `503` and this path says `503` too, hemogoblin starts the model again once nothing is streaming, at most three times in a row. |
| `needs_free_mib` | Free GPU memory required before starting. `0` skips the check. |
| `start_s` | Longest wait for `health` to turn `200`. |
| `stop_s` | Grace after SIGTERM before the process group is killed. |
| `ttl_s` | Unload after this long idle. `0` never unloads. The home model is never unloaded for idleness. |
| `drain_s` | Patience: how long a request for this model waits for another model before evicting it. |
| `linger_s` | Grip: how long after its last request this model resists eviction. |

Set `needs_free_mib` from what you observe. Load the model alone, ask a question, read its usage from
`nvidia-smi` and add a little. The check reads the first GPU listed and needs `nvidia-smi` on `PATH`.
Zero skips the check.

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
