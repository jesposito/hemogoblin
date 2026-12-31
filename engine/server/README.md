# Model server

The server maps all configured GGUF files at startup, binds their decoders and keeps each model open until shutdown. A request selects the model by name. Each model has its own bounded channel and one owner for its sequence state. A worker waiting for GPU admission sleeps on a reply channel until prefill succeeds, fails or the client leaves. Different models can answer concurrently.

## Run

From the workspace root, with your own GGUF files:

```sh
blood build server.main --release -o build/server
build/server --port 0 small=/path/to/SmolLM2-135M-Instruct-Q8_0.gguf other=/path/to/another.gguf
```

The listener is always IPv4 loopback. The default port is 8095. Port 0 chooses a free port and prints it on stderr. SIGTERM and Ctrl-C drain the server.

Each argument has the form `[NAME=]FILE[,SECOND_SHARD][,LOOP_FILE@PASSES]`. Omit the name to use the first file's stem. Names must be unique. A split Qwen4 model needs both shards in order. Use `@2` or `@3` on the loop add-on to select its two- or three-pass weights. For plain decoding omit the add-on. `--ggml` enables GGML activation rounding on Qwen4 and the generic CPU decoder. By default CPU inference uses float activations.

## HTTP

| Route | Result |
| --- | --- |
| GET /health | `ok` |
| GET /health/models | Per-model CPU and GPU request counts, cancellations, last device and time to the first sampled token in ms |
| GET /v1/models | All configured names in argument order |
| POST /v1/chat/completions | Chat messages rendered by the model's template |
| POST /v1/completions | A text prompt |

For either POST, omit `model` to use the first model. An unknown name returns 404. Each queue holds up to 64 waiting requests. A full queue returns 503. The response header `X-Engine-Device` identifies the actual backend.

```sh
curl -N "http://127.0.0.1:$PORT/v1/chat/completions" \
    -d '{"model":"voice","messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":3,"stream":true}'
```

`eng_api` reads request fields and writes JSON or server-sent events. A stream ends with a final chunk carrying usage and finish reason, then `[DONE]`. The default sampling settings are temperature 0.8, top-k 40, top-p 0.95 and min-p 0.05. Temperature zero selects greedily. Both routes support stop strings, a seed, repeat penalty and maximum reply length. JSON object requests use a grammar. Tool definitions start a lazy Hermes grammar at the tool-call marker. The server emits generated text. It does not convert tool-call text into structured deltas.

Whole responses and final stream events include `usage.timings`. Durations are in microseconds and saturate at 4,294,967,295. Rates use the tokens actually evaluated, excluding cache hits.

| Field | Measurement |
| --- | --- |
| `device`, `resident_hit` | Backend used and whether the model was already on the GPU |
| `load_us` | Successful GPU acquisition including upload and state preparation, zero for CPU |
| `prompt_us`, `prompt_tokens_per_second` | Time and throughput of the uncached prefill |
| `first_sample_us` | Time from prefill completion to the first sampled output, including any grammar mask |
| `first_decode_us`, `decode_tokens_per_second` | First incremental evaluation and throughput over all incremental evaluations. Both are zero when prefill alone produced the reply. |

`--context` limits the combined prompt and reply. The server also uses that limit when choosing short or long RoPE factors for Phi-3. A prompt that leaves no room returns 400. The reply length is capped at the remaining room. A disconnected client drops its flight. For whole responses the server sends an occasional leading space, valid in JSON, so a failed write can reveal the disconnect.

## In-memory reuse

Each CPU model has a `slots.Manager` with a single sequence. The next request reuses the longest available valid prefix. The last prompt token of an identical request is evaluated again to recover logits. `usage.prompt_tokens_details.cached_tokens` reports the actual reuse. Attention-only state can truncate to any prefix. Recurrent state can continue directly or restore one of three full checkpoints at prompt boundaries and just before the last prompt token. If the common prefix ends between checkpoints, the remaining suffix is evaluated again. Full snapshots copy the attention history too, which can consume considerable RAM on long prompts. No state is written to disk.

## Device admission and switching

`--gpu` requires successful device admission and prefill before the HTTP worker returns 200. A model that cannot obtain a region, upload or prefill returns 503. `--cpu-fallback` explicitly permits CPU execution when device admission fails. A failure after streaming starts aborts that reply. Check `/health/models` and the device header to distinguish the paths.

One `eng_gpu.Session` reserves at most the sum of the model plans, capped by measured free memory after context creation minus the driver's headroom. Each model has its own region. The server reuses resident weights, and serializes activation and evaluation under one lock. Requests can interleave between calls. A request pins its region until completion or cancellation. If no region fits, the least recently used eligible idle model is dropped and its mapping stays open.

- `--linger-s` protects recently used idle models. `--drain-s` limits the wait for busy regions and overrides linger once the deadline is reached. Busy regions are never evicted.
- `--ttl-s` unloads idle models. Zero disables expiry. `--home NAME` loads that model initially and exempts it from expiry. `--home-after-s` sets the delay before restoring it to an empty card.
- The GPU context cap is 512 tokens. The adapters batch up to 32 inputs at a time. GPU LLaMA can truncate attention history. A recurrent device sequence can extend its live history or reset after a divergence.
- Nano keeps embedding rows and the backing expert banks on the host. Each expert block caches 16 experts on the GPU, clamped to the range from the number used by one token to the total in that block. Qwen4 reserves 768 MiB above the tensor estimate for projections, workspace and caches. Models whose reservations exceed the arena can evict one another between requests.

Use `--switch-probe` with exactly two models for a short benchmark. It starts an ephemeral loopback listener, streams three greedy replies in first, second, first order, prints microseconds to the first data event and to completion, then exits. The first event includes queueing, any upload and prefill. It excludes process startup. With `--gpu` each acquisition logs whether the model was already resident, the time to reserve, upload and prepare it, the context limit, planned and used bytes, total reserved bytes and arena capacity. The probe also reports prefill, first sampling and first decode times. The first sample comes from prefill logits. The first decode evaluation produces the next token and can finish after the first event. The probe fails if any response used the CPU. Run a GPU probe only in an approved window.

## Checks

```sh
blood check eng-model server
blood lint eng-model server
blood test eng-model server --release --timeout 300 --show-output
```

The tests read model files from a `models/` directory at the workspace root, which is not in the repository: `SmolLM2-135M-Instruct-Q8_0.gguf` and the small fabricated fixtures `ref-qwen4/{tiny,loop}.gguf`, `ref-qwen35/tiny.gguf` and `ref-nano/{tiny,chat}.gguf`. A test whose file is absent is skipped. They exercise concurrent loopback streams, whole replies, direct greedy comparisons, cancellation, context limits, prefix counts, loop dispatch, queue saturation, shutdown and simulated admission failure. The optional LLaMA device round trip requires `HEMO_GPU_TEST=1` and GPU coordination. Its default early return does not exercise the GPU.
