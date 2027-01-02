# Manage local model servers on one GPU

### Let the manager start the server

Build the manager in the repository root with `blood build -o hemogoblin`. Follow the [CPU walkthrough](cpu-walkthrough.md) to build the engine and define `ask_small`. Stop the engine with Ctrl-C first. In the top folder, start the manager with
[one engine on the CPU](../examples/engine.json). The paths in this file are relative to that folder.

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

## How the manager shares the GPU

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

[The two-model example](../examples/two-brains.json) starts two external llama.cpp servers in turn.
It needs your own `llama-server` and two GGUF files. Change the program and model paths, ports
and memory thresholds before you run it. The voice model loads at startup and holds the card for
45 seconds after use, so the first request for the coder may wait.

### Running as a user service

First check that a chat works in the foreground. Stop that manager before starting another.
The [example unit](../examples/hemogoblin.service) expects the manager at
`~/.local/bin/hemogoblin` and your config at `~/.config/hemogoblin.json`. Install the manager
there and use absolute paths to the server and model in the config. The service can start in
a different folder. The manager passes arguments straight to the program, so `~` and `$HOME`
in JSON stay literal.

Copy the unit to `~/.config/systemd/user/`, creating the folder if needed. Run
`systemctl --user daemon-reload` and `systemctl --user enable --now hemogoblin`. Try the
same chat again. Check `journalctl --user -u hemogoblin` if it fails.
To stop it and turn off automatic startup, run `systemctl --user disable --now hemogoblin`.

## Configuration

One JSON file. Every field is required. See [one engine](../examples/engine.json) or
[two external servers](../examples/two-brains.json).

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
| `waits_turn` | `true` means this model never pushes another one off the GPU. Requests for it get a 503 until the GPU is free. Good for a voice model that should stay quiet while a coding agent works. Off unless you set it. |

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
