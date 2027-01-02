# Model server

The server maps all configured GGUF files at startup, binds their decoders and keeps each model open until shutdown. A request selects the model by name. Each model has its own bounded channel and one owner for its sequence state. A worker waiting for GPU admission sleeps on a reply channel until prefill succeeds, fails or the client leaves. Different models can answer concurrently. A model waiting for card space wakes on release or at its next linger or drain deadline. A waiting `/forget` wakes when the chat ends and again when its owners acknowledge the erase. Shutdown wakes all three waits.

## Run

Start with the [quick start](../../README.md#quick-start) if you have not run a model yet. These commands start in the folder that contains `workspace.blood`, with your own GGUF files.

```sh
blood build server.main --release -o build/server
build/server --port 49385 small=models/SmolLM2-135M-Instruct-Q8_0.gguf other=models/another.gguf
PORT=49385   # in the terminal you send requests from
```

The listener is always IPv4 loopback. `--host` accepts only `127.0.0.1` or `localhost`. The default port is 8095. Port 0 chooses a free port and prints it on stderr. On SIGTERM or Ctrl-C the listener stops accepting connections at the next signal check. Existing HTTP requests have up to five seconds to finish. Longer streams can be cut short. Generation tasks finish pending work before exit. Stop new requests and wait for active replies before sending SIGTERM if every reply must complete.

Each argument has the form `[NAME=]FILE[,SECOND_SHARD][,LOOP_FILE@PASSES]`. Omit the name to use the first file's stem. Names must be unique. A split Qwen4 model needs both shards in order. Use `@2` or `@3` on the loop add-on to select its two- or three-pass weights. For plain decoding omit the add-on. `--ggml` enables GGML activation rounding on Qwen4 and the generic CPU decoder. By default CPU inference uses float activations.

## What fits

Put `fit` before the files to ask what your card can hold, before you start anything:

```sh
build/server fit models/one.gguf
build/server fit voice=models/one.gguf coder=models/another.gguf
```

It answers in one sentence for each file: it fits whole, it fits with part of it in RAM, or it does not fit and what you can do. With several files it also says whether they fit together or take turns. It takes the same flags as a start, so you can put `fit` in front of your usual command line. It loads no model and does not talk to a running server. Memory that other programs hold on the card, a running server included, counts as taken. The answer holds for the memory free at that moment and says nothing about speed.

## Flags

Run `server --help` for the list. A saved choice for a model takes priority over a startup flag. Check `/health/models` to see what the server chose and why.

| Flag | Default | What it does |
| --- | --- | --- |
| `--port` | 8095 | Listen on this local port, or use 0 to choose a free port and print it. |
| `--host` | 127.0.0.1 | Use 127.0.0.1 or localhost to serve only this computer. |
| `--key-file` | Off | Read the bearer token for all requests from this private file. |
| `--idle-load-file` | idle-load.json | Read and save settings for named models in this file. |
| `--threads` | 8 | Use 1 to 8 processor threads. |
| `--gpu` | Off | Run on the graphics card instead of the processor. |
| `--cpu-fallback` | Off | Let the processor answer if the graphics card cannot take a request. |
| `--ggml` | Off | Use GGML rounding for supported processor calculations. |
| `--context` | Automatic | Limit the total tokens in a prompt and its reply. Without it the server picks what fits your card, or the model's own limit on the processor. |
| `--nano-context` | 0 | Set a shorter limit in tokens for Nano only, or use 0 to keep the usual limit. |
| `--chats` | 8 | Let Dory 2 or a plain model with `--swarm` enabled answer up to this many chats at once. It takes fewer if card memory is short, and 1 answers one after the other. |
| `--swarm` | off | For plain attention models, use `shared` to copy matching beginnings, or `separate` to give each request a full read. |
| `--fast` | Automatic | Use rounded calculations on supported cards even for models that usually run faster at full precision. |
| `--exact` | Off | Use full precision on the card instead of fast mode. It reads and writes slower. |
| `--cache` | Automatic | Use f16 to halve the card memory for chat history on Qwen3.5 and Qwen4, or f32 for full precision. Other models always use f32. |
| `--temp` | Model or 0.8 | Set how much answers vary, or use 0 to choose the most likely token each time. |
| `--top-p` | Model or 0.95 | Keep the most likely tokens up to this share of the total probability. |
| `--top-k` | Model or 40 | Choose from this many of the most likely tokens, or use 0 for no limit. |
| `--min-p` | Model or 0.05 | Skip tokens less likely than this fraction of the most likely token. |
| `--overflow` | swap | Allow idle models to leave the card with swap, or keep some Qwen4 experts in RAM with ram. |
| `--lock-experts` | Off | Try to keep Qwen4 experts used for RAM overflow in physical memory. |
| `--gpu-headroom-mib` | 512 | Leave this much card memory free, in MiB, for games and other programs. Counted once, when the server starts. |
| `--nano-slots` | Fills the free card | Set how many experts per Nano block stay on the card. Leave it out and Nano takes the room that the other models leave. |
| `--routing` | Off | Give MODEL=FILE to load these experts into RAM first while idle, once per model. |
| `--keep-free-mib` | 16384 | Keep this much RAM available when sizing Nano GPU expert stores. Override per model with `keep_free_mib`. |
| `--routing-slots` | Off | Give MODEL=FILE to fill empty expert slots on the card first, once per model. |
| `--learned-fill` | Off | Remember which experts were missing and load those first while idle. |
| `--idle-load` | Off | Name a model to load into spare card memory while idle, repeating the flag for each model. |
| `--idle-after-s` | 30 | Wait this many quiet seconds before loading idle models. |
| `--linger-s` | 0 | Protect a recently used model from eviction for this many seconds while another waits. |
| `--drain-s` | 30 | Wait up to this many seconds for a busy card. |
| `--ttl-s` | 0 | Unload a model after this many idle seconds, which frees the card for games. 0 keeps it loaded. |
| `--forget-after-minutes` | 0 | Erase chats after this many idle minutes, or use 0 to turn off the timer. |
| `--suspend-mib` | 4096 | Limit RAM for saved chats and checkpoints in MiB, or use 0 to keep only the latest chat. |

In a Dory 2 request, `num_loops` sets how often the model goes over each word, from 1 up to the most its file allows. Fewer passes answer faster. Leave it out to use the number in the file.

`server chats` and `server forget` also accept `--port` and `--key-file` to reach the same server. The following flags apply to `server forget` only.

| Flag | Default | What it does |
| --- | --- | --- |
| `--chat` | All chats | Erase only the chat with this number from `server chats`. |
| `--wait-ms` | 0 | Wait this many milliseconds for a busy chat to finish, up to 300000. |

## Local access

By default, any local process can use the server. Set `--key-file FILE` to require a bearer token on every route, including health and model listings. Use a private regular file with permissions 0600 or 0400 containing one line of visible ASCII without spaces. The server reads it at startup. The control commands accept the same option. Keep the key out of arguments, logs and model settings. Every POST also requires a Host header matching the listener's port and either `localhost` or `127.0.0.1`. Browser origins are disabled, so a POST with any Origin header is refused even if its key is valid.

## Conversations

```sh
build/server chats --port "$PORT"
build/server forget --chat 3 --wait-ms 2000 --port "$PORT"
build/server forget small --port "$PORT"
build/server forget --port "$PORT"
```

The last command clears every chat. Each listing gives an opaque numeric `chat` identifier, `model`, evaluated `tokens`, retained `bytes` and `age_s` since the last use. IDs are local to the running process. A model can have separate CPU and GPU histories when CPU fallback is allowed. The byte count includes retained checkpoints and token IDs. Device sizes may include fixed work buffers.

Send JSON to `POST /forget` with exactly one selector, such as `{"chat":3}`, `{"model":"small"}` or `{"all":true}`. Add `"wait_ms":2000` to wait for a busy model, up to 300000 milliseconds. By default an active, queued or still streaming request on any selected model returns 409 before any chat is cleared. An unknown model or chat returns 404. The result reports the number forgotten and their total retained bytes. A device wipe failure shuts down the session and cannot report success.

Forgetting clears retained IDs, live histories, checkpoints, saved RAM images and shared device transfers. Loaded weights stay available. `--forget-after-minutes N` requests the same cleanup for idle conversations, disabled by default. Only forgetting everything also clears learned routing counts for configured models from memory and disk. Explicitly supplied routing seeds are left alone. Warm expert pools, previously freed memory, swap, clients and external logs can still retain traces. The server keeps no on-disk chat history.

## HTTP

| Route | Result |
| --- | --- |
| GET /chats | Retained conversation metadata without text or token values |
| POST /forget | Clear a conversation, a model’s chats or all chats |
| GET /health | 200 `ok` when ready, 503 with a reason during GPU setup, shutdown or when a required model cannot fit |
| GET /health/models | Per-model settings, CPU and GPU request counts, cancellations, last device and time to the first sampled token in ms |
| POST /admin/models/settings | Update selected settings for one configured model |
| GET /v1/models | All configured names in argument order |
| POST /v1/chat/completions | Chat messages rendered by the model's template |
| POST /v1/completions | A text prompt |
| POST /v1/messages | Anthropic-style messages with system text, thinking, tools and streaming. Claude Code can use it |
| POST /v1/messages/count_tokens | How many tokens such a request takes, without an answer |

For either completion endpoint, omit `model` to use the first model. An unknown name returns 404. Each queue holds up to 64 waiting requests. One more gets 503 with a message to try again in a moment and a `Retry-After` header. A request whose client closes the connection, or only its sending side, ends: a waiting one leaves the queue, and a prompt that is being read stops at the next call to the model, which stays loaded. The response header `X-Engine-Device` identifies the actual backend.

```sh
curl -N "http://127.0.0.1:$PORT/v1/chat/completions" \
    -d '{"model":"small","messages":[{"role":"user","content":"hello"}],"temperature":0,"max_tokens":3,"stream":true}'
```

`eng_api` reads request fields and writes JSON or server-sent events. A stream ends with a final chunk carrying usage and finish reason, then `[DONE]`. The server takes sampling values from the model file where it can. See [Model settings](#model-settings) for the order of choices. Temperature zero selects greedily. Both routes support stop strings, a seed, repeat penalty and maximum reply length. JSON object and JSON Schema requests use the grammar described below. For chat requests with tools, the server selects the tool grammar from the chat template. It recognizes Qwen XML, Hermes JSON, Llama, Mistral, Nano, Muse Glimmer, Gemma 4 and Inkling 2. Qwen XML, Muse, Gemma 4 and Inkling 2 check function names, required fields and common parameter types. Full JSON Schema validation is outside these checks. Whole replies use `message.tool_calls` and streams use indexed `delta.tool_calls`. The server waits for a complete call before emitting its ID, function name and UTF-8-safe argument fragments. The final reason is `tool_calls`. Malformed calls produce an `invalid_tool_call` error. Chat replies put reasoning in `message.reasoning_content` or streamed `delta.reasoning_content`, with or without tools. If the template opens a thinking block, the first generated token belongs to that block. Nano can open one in the reply with `[THINK]`. A reply cut short inside the block keeps the partial reasoning separate from `content` and reports `length`. Text completions keep the original text. Assistant tool histories accept stringified JSON arguments and preserve IDs for follow-up tool results.

Gemma 4 puts thoughts in `<|channel>thought` blocks. A tool call can end a thought directly. The server parses Gemma’s quoted strings, nested objects and arrays into JSON arguments and stops at the tool response marker so the client can run the tool. A truncated call returns an error.

Inkling 2 emits one model message per thought, answer or tool call. The server reads through `<|end_message|>` and stops at `<|content_model_end_sampling|>`. An invocation must carry the same function name in its header and JSON body, with `args` as an object.

Chat requests can set `reasoning_effort` for Inkling 2 (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) and Muse Glimmer (`low`, `medium`, `high`, `xhigh`). When omitted, the embedded template selects its default. Reasoning and visible output share the same `max_tokens` budget.

Nano accepts `reasoning_effort` values `low`, `high` (default), `max` and `off`. `none` means `off` and `minimal` means `low`, here and for Qwen4. With `off` the prompt ends in an empty, closed thinking block and the server blocks another one. A positive `reasoning_budget_tokens` limits the tokens inside the block. When the limit is reached, the server feeds the closing token back to the model so it can answer or call a tool. Both tags count toward `max_tokens`. For an explicit budget the server reserves `min(max(512, N / 4), N / 2)` tokens for the answer, where N is the smaller of the requested limit and remaining context. Off takes precedence over a budget.

Muse Glimmer receives the local date at request time. Its `to=self` messages go to reasoning, while `to=user` and `to=commentary` go to content. The server reads through intermediate `<|eom|>` markers and checks that each Atem invocation names the same tool as its recipient. A truncated invocation returns an error without dispatching the partial call.

Whole responses and final stream events include `usage.timings`. If you omit `seed`, the server draws one for each request. To repeat a draw, send the seed in `usage.timings.seed` with the same prompt, model and settings. An explicit `seed` of 0 works too. Durations are in microseconds and saturate at 4,294,967,295. Prompt and decode rates count evaluated tokens, excluding cache hits.

| Field | Measurement |
| --- | --- |
| `device`, `resident_hit` | Backend used and whether the model was already on the GPU |
| `class`, `substituted_experts` | Mode selected for this reply (`exact`, `f16`, `int8` or `biased`) and the number of expert substitutions |
| `load_us` | Successful GPU acquisition including upload and state preparation, zero for CPU |
| `prompt_us`, `prompt_tokens_per_second` | Time and throughput of the uncached prefill |
| `first_sample_us` | Time from prefill completion to the first sampled output, including any grammar mask |
| `first_decode_us`, `decode_tokens_per_second` | First incremental evaluation and throughput over all incremental evaluations. Both are zero when prefill alone produced the reply. |
| `write_tokens_per_second` | Output tokens divided by elapsed wall time from completed prefill to final usage assembly. Includes sampling, grammar checks, decode and stream formatting. Excludes client network delivery. |

The reply class describes how the server answered, even when a request fell back to the processor.

- `exact` uses the ordinary calculations and full precision for chat history.
- `f16` uses the ordinary calculations and keeps attention history at half size, so the last digits can differ.
- `int8` uses fast mode, which rounds some calculations, so some answers are worded differently. This label takes precedence when the cache also uses `f16`.
- `biased` is reserved for replies that substitute experts.

`--context` limits the combined prompt and reply. Phi-3 models carry two position tables: above a limit of 4,096 tokens the server uses the long one, as the file says, so the same question can get a differently worded answer than below it. A prompt that leaves no room returns 400. The reply length is capped at the remaining room. A disconnected client drops its flight. For whole responses the server sends an occasional leading space, valid in JSON, so a failed write can reveal the disconnect.

## Reusing a long beginning

Start the server with `--swarm shared --chats 4` to let four requests to a plain model such as Qwen3 4B use the same system prompt and tools. The first request reads the beginning. The others wait until it has read the words they share, then copy only the matching tokens’ keys and values. Each reads its own ending. Even an identical prompt reads its last token to predict the next word. The reply gives the number copied in `usage.prompt_tokens_details.cached_tokens`.

Use `--swarm separate` to run the same number of chats with a full read each. Both settings keep one copy of the model and reserve a separate history for each place. Each place runs in turn. When a request ends, the server erases its private ending. With `--swarm shared` on the card it keeps the last beginning actually copied between chats in one idle place. A later prompt must match every token of that beginning. The server reads from this copy without changing it. It gives up the copy when all places are needed or the model leaves the card. See `GET /chats` for its number and use `POST /forget` to erase it. The processor and `separate` mode keep no finished opening. A model-wide forget during a request waits up to `wait_ms` or returns 409. Only use sharing among clients you trust with the same prompts, since the count and timing can reveal a match.

The default `--swarm off` keeps the usual queue and reuse between requests. A different cut through a prompt can change rounding on the card and may change the answer. Dory 2 keeps its own rules below.

## Several chats in one step

`--chats` sets how many people or programs a Dory 2 model can answer at the same time, at most: 8 if you set nothing, up to 64, and `--chats 1` goes back to one after the other. On the GPU the server takes as many as fit beside your other models, at least one, and says the number, the reason and the setting that changes it in its log and as `chats_at_once` and `chats_why` in `/health/models`. Changing it needs a restart and loses nothing. Each step takes the next token of every chat and a piece of any prompt still being read. While others are writing that piece is kept small, so their words come up to about three times as far apart as usual until the prompt is read. Memory for all places is reserved when the model loads. A request beyond that number waits in the model's queue. Each request reads its whole prompt and its place is wiped at the end, so `cached_tokens` is always 0 and there is no chat to keep or forget.

`num_loops` in a request sets how long the model thinks over each word: fewer loops answer faster, more loops take more care. Write `"num_loops":N`, from 1 to the most the file allows. It applies to that request only. Without it the number in the file applies, shown in the log at start and as `num_loops` and `loops_why` in `/health/models`. Any other model refuses the field with 400. Chats with different numbers share steps. In a file whose loops share one cache (`recurrent_kv_cache_mode` is `last_loop`), an answer at more than one loop depends on the pieces its prompt was read in, and so on what else was running.

If the model has to be loaded first and that fails, the request gets 503 with the reason. Requests that arrive while it loads, or wait for a place, are accepted at once with 200, so that they don't hold up other models. If one of those fails later, the reason arrives in the reply's body, for a stream as its last event.

## In-memory reuse

Outside swarm mode each queued CPU model keeps up to eight chats in a `slots.Manager`, within `--suspend-mib` for each model. The chat unused for longest goes first, and the one in use always stays. With `--suspend-mib 0` a model keeps one chat. The next request reuses the longest available valid prefix. A prompt that leaves a chat before its latest turn gets a copy of the shared beginning, so chats that take turns keep their places. The last prompt token of an identical request is evaluated again to recover logits. `usage.prompt_tokens_details.cached_tokens` reports the actual reuse. Attention-only state can truncate to any prefix. Recurrent state can continue directly or restore one of three full checkpoints: at the reply start of a chat, just before the last prompt token and at the end of the prompt. If the common prefix ends between checkpoints, the remaining suffix is evaluated again. Full snapshots copy the attention history too, which can consume considerable RAM on long prompts. Prompt histories remain in memory.

## Device admission and switching

`--gpu` requires successful device admission and prefill before the HTTP worker returns 200. A model that cannot obtain a region, upload or prefill returns 503. `--cpu-fallback` explicitly permits CPU execution when device admission fails. A failure after streaming starts aborts that reply. Check `/health/models` and the device header to distinguish the paths.

One `eng_gpu.Session` reserves at most the sum of the model plans, capped by measured free memory after context creation minus the driver's headroom. Each model has its own region. The server reuses resident weights, and serializes activation and evaluation under one lock. Requests can interleave between calls. A request pins its region until completion or cancellation. If no region fits, a request may borrow part of an idle model’s weights. If no range fits, the server evicts the least recently used eligible idle model and keeps its mapping open.

- `--linger-s` protects recently used idle models. `--drain-s` limits the wait for busy regions and overrides linger once the deadline is reached. Busy regions are never evicted.
- `--suspend-mib` sets how much RAM the server may use to keep chats, so that going on with one is quick: 4096 MiB if you set nothing, and 0 keeps only the latest chat. The server says at start, and in `chats_kept` of `/health/models`, what holds for each model. On the card this works for Qwen4 and Nano, which share the limit with each other and with the checkpoints below. One model can have several saved conversations. When a request goes on with a saved one, the server first sets the live one aside if at least 256 tokens of it would have to be read again. Each saved conversation keeps its own checkpoints. The oldest saved conversation goes first when space runs low, whichever model it belongs to. The server keeps 6 GB of available RAM in reserve. A conversation that exceeds either limit is skipped and logged. `/health/models` reports `suspended_bytes` for each model.
- On eviction the server saves only evaluated token IDs and live decoder state, including the attention index and recurrent and n-gram histories. A new request can extend that exact sequence or resume from a checkpoint in the common prefix. At least one new evaluation supplies fresh logits. File identities, loop passes, arithmetic mode and cache format must match. Nano can resume with a different number of expert slots. A different prefill batch, expert placement or context limit is fine if the prompt still fits. A mismatch or a failed transfer starts a fresh prefill. Restored tokens count towards `usage.prompt_tokens_details.cached_tokens`. Snapshots stay in process memory and are zeroed on removal or graceful shutdown. The server writes no conversation file.
- Qwen4, Qwen3.5 and Nano keep checkpoints in host RAM at the first user boundary, every 4096 tokens of a long prefill and the four most recent reply starts. The Qwen models take the reply checkpoint before the assistant header of the last message, whatever the template writes after it. Another tool result can replace that header, and a chat program can leave out the thinking text of earlier answers, without the chat being read again. With effort `off`, Nano takes it before the empty thinking block, which the next turn leaves out. Each checkpoint holds recurrent and short-term history. Attention stays in the active sequence and is truncated on rewind. Estimated sizes for one three-pass Qwen4 checkpoint and one Nano checkpoint are 119 MB and 32 MB respectively. One checkpoint of a 9B Qwen3.5 is 54 MB and of a 27B 162 MB. The size does not depend on the length of the chat. The budget sheds periodic checkpoints first. See `checkpoint_bytes` on each model for the live conversation; those of a saved one count in `suspended_bytes`.
- Nano on the GPU can keep two saved starts per model. For example, a request with tools and one without can each reuse their own system prompt. The server compares two previous openings and saves only a shared prefix of at least eight tokens, ending before the first user message. It restores the longest exact match into an empty sequence and drops the oldest start first. Comparison data includes the system tokens and one token of the first user message for each opening. Starts and comparisons count toward `--suspend-mib` and `checkpoint_bytes`. They stay in RAM. A whole chat takes priority. Forgetting the chat, changing the model file or arithmetic mode, or losing the last live or saved chat wipes both starts and comparisons.
- With a Nano host tier, `usage.timings.prompt_ram_hits` and `prompt_tier_reads` count expert hits and reads while processing the uncached prompt, through the scores for the first token. They exclude later decode steps. A read may be served by the operating system's page cache.
- The prefix log reports token counts and the first differing position, starting at one. Zero means the shorter sequence matched through its end. `checkpoint` is the nearest usable boundary and `reused` is the number actually reused. A `zero_reason` of 0 means reuse succeeded, 1 means empty history, 2 means a mismatch at the first token, 3 means no usable checkpoint and 4 means a matching prompt still needed fresh logits. These lines contain no text or token values.
- `--ttl-s` unloads idle models. Zero disables expiry. Models selected for idle loading are exempt from expiry. While no model is loaded and nobody waits, the server gives its card memory back, so a game started then finds room. The next request takes it again. If another program holds too much by then, the request is refused with the memory it needs, and the one after it tries again. With a model selected for idle loading the server keeps the memory.
- The server limits each chat to what the model was trained for and what fits on the card. With several models the server first shares the memory budget so they can stay loaded together. The target for each is 8,192 tokens or its own limit if lower. In the default swap mode, only a model below that target gets a second calculation with the card to itself. If that gives it a longer chat, the models may need to take turns. With `--overflow ram` the models must fit together and keep the shared plan. The usual history budget is half the memory left after the weights, bounded by an eighth and a quarter of the card and by the space available. The startup log and `context_why` in `/health/models` explain the choice. If less memory is free when the card is opened, the limit goes down and one line says so. An explicit `--context` is never changed, except that no model goes past its trained context. A larger `--context` takes more card memory. `/v1/models` reports each limit as `context_length`, `max_model_len` and `meta.n_ctx`, and the trained one as `meta.n_ctx_train`. `--nano-context` optionally lowers that limit for Nano only. For example, `--context 65536 --nano-context 8192` reserves a shorter voice history. Check the effective `context` in `/health/models`. Longer contexts can require eviction or exceed available device memory. GPU LLaMA can truncate attention history. Qwen4 and Nano can also rewind to a checkpoint. Other recurrent device models restart when the prompt diverges.
- Nano keeps embedding rows and expert banks on the host. `--nano-slots` sets the preferred number of experts per block. Without it the plan for all models counts Nano with 16, and Nano then takes as many as fit beside the others, or, if they do not all fit, beside the largest one that does. The server plans exact and fast caches separately. Fast passes hold 8,192 tokens when their allocation fits at the same slot count, and 4,096 otherwise. If reducing the cache lets all models fit, it takes the largest count that fits. Otherwise it targets the largest count that fits each model on its own. Each block always has room for one token's selected experts. The log shows the target, budget, bytes saved and remaining deficit.
- Qwen4 keeps embedding rows on the host and reserves logits for the final prompt row. The plan counts weight tensors, batch workspace, n-gram projections, loop buffers and sequence state for the selected context and passes. It tries 1,024 prompt rows first for a model without a loop and 512 for one with a loop, capped by context length, then successively smaller batches. Expert pools are planned at 512 rows, so a tight card loses the larger batch before any expert. It first tries to keep all models together with the requested Nano cache, then with the minimum cache. If those plans exceed capacity, it chooses the largest batch that lets each model run alone. Each successful upload releases unused space. Eviction logs show the model index, bytes freed, request size, free space and whether the limiting factor was capacity or fragmentation.
- Qwen4 reads first-shard ranges through two readers and four 16 MiB pinned pages. The loader checks the original file identity, size and timestamps against an open descriptor before and after transfer. It retries with buffered reads only if direct reads are unsupported. Keep every mapped file unchanged while the server runs. A changed first shard requires reopening the model.

## Structured answers

Send `response_format` on either completion route. Use `{"type":"json_object"}` for any object. For a particular shape, supply the schema itself in `json_schema.schema`. For example, this allows just two answers.

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "decision",
      "schema": {
        "type": "object",
        "properties": {"answer": {"enum": ["yes", "no"]}},
        "required": ["answer"],
        "additionalProperties": false
      }
    }
  }
}
```

With tools and a schema, the model can make a tool call or give an answer that follows the schema. Set `tool_choice` to `"none"` for the answer alone or `"required"` for a tool call. The server uses the [schema features supported by the grammar](../eng-grammar/README.md). If a field allows more than the schema asks for, the server logs a warning once for that field. A token limit or stop string can cut an answer short.

## Model settings

`GET /health/models` reports `prefill_batch` and `nano_slots` for the GPU plan. Zero means the field does not apply. A Nano mode switch updates the count when the new cache loads.

The startup log and `GET /health/models` show where each sampling value came from. Look under `sampling_profiles` for the values, their `sources` and the same explanation as in the log. The four numbers on the model itself describe its usual mode. A request changes only its own reply.

The server chooses each value separately. A request wins over a saved model setting, which wins over a startup flag. Where you left the value out, the server reads `general.sampling.temp`, `top_p`, `top_k` and `min_p` from the main GGUF file under the same prefix. Missing or invalid values fall back to 0.8, 0.95, 40 and 0.05 respectively. The log and `sampling_warnings` name any invalid or unsupported fields.

Qwen4 uses the recommended min p of 0 in both modes. With thinking on, the coder's file gives temperature 1, top p 0.95 and top k 20. When the template accepts `"reasoning_effort":"off"`, the server closes the thinking block in the prompt and uses temperature 0.7, top p 0.8, top k 20 and presence penalty 1.5. These recommendations take the place of the file values. Your own choices still win. A text completion uses the usual mode.

On either completion route, `repeat_penalty` adjusts each token seen in the last 64 tokens once. Values above 1 discourage repetition. The default of 1 leaves the scores alone. Then `presence_penalty` subtracts the amount once from the score of each distinct token among the last 64 tokens of the prompt and reply. It defaults to 0 except for Qwen4 chat with thinking off. Set it to 0 in the request to turn it off.

Set startup defaults with `--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0`. The corresponding fields in `POST /admin/models/settings` are `temp`, `top_p`, `top_k` and `min_p`. The saved fields override startup flags only for the named model. Both completion endpoints accept per-request overrides using `temperature`, `top_p`, `top_k` and `min_p`. Explicit zero values are respected. Temperature must be nonnegative, top-p must be greater than zero and at most one, and min-p must be between zero and one inclusive. Top-k zero allows the full vocabulary.

The startup log and `/health/models` explain how much card memory the model needs (`memory_why`). For Nano they also explain the number of experts kept on the card (`nano_slots_why`) and the RAM budget (`host_tier_why`). The budget is a limit. Check `host_tier_ready_mib` for the amount allocated so far.

GPU readiness checks that the session opened and each model has a plan within the measured arena, including any required RAM overflow plan. Models can still load on demand. A successful health check cannot guarantee that a later transfer will succeed or an active reply will release its region before the drain deadline. With explicit CPU fallback, a working CPU path suffices.

Read current values with `GET /health/models`. Send a JSON object with `model` and the fields to update. Omitted settings keep their previous values.

```sh
curl "http://127.0.0.1:$PORT/admin/models/settings" \
    -H 'Content-Type: application/json' \
    -d '{"model":"small","idle_load":true,"idle_order":1}'
```

The server saves settings by model name in `idle-load.json` in its working directory. Use `--idle-load-file FILE` to choose a separate file for each server. Before reporting success, the server writes the new settings to disk, replaces the file and syncs its directory. A failed save returns 500 and leaves the running settings unchanged. If the file is unreadable or contains invalid settings, the server warns once and starts with the command-line choices and defaults. It leaves the file untouched until you save a change. To recover any old settings, repair the file and restart before saving changes.

Add `"aliases":["short","alternate"]` to a model's settings file entry and restart to accept those names on both completion endpoints. Each name must be nonempty and unique across the models served. Requests share the model's queue, settings and cached conversation. Replies echo the requested name. Use the primary name for routing lists, settings changes and forgetting a conversation. A proxy that forwards the request body unchanged must route the aliases to this same process.

- `lend` defaults to true. An idle model may lend a contiguous part of its immutable weights to one other model. The lender keeps its chat on the device and cannot run until the bytes return. A request to the lender waits for an active borrower, evicts an idle borrower immediately and reloads the range from the original file. If the return fails, the server releases the loan and reloads the model on demand. It uses a compatible saved prefix if one already exists. Otherwise it reads the entire prompt again. Lending itself makes no extra copy of the conversation. Set `lend` to false to stop lending. With `idle_load` enabled the lender also takes back its space in the background, checking for new work between read groups. Health reports `lent_bytes` and the logs report bytes and milliseconds in each direction.
- `nano_slots` sets a per-model target of 1 through 512 expert slots per block on Nano GPU models. Without a setting Nano fills the free part of the card when it loads. If that room is taken, it loads with 16, and when it must borrow, the server tries 64 first. Chat lengths and the other models are planned as if Nano had 16. An explicit `--nano-slots` or per-model target overrides all of this. The planner respects the model’s expert count and minimum active experts and can use fewer slots to fit. Health reports `nano_slots_target` and `nano_slots` for the active pool or the plan for an unloaded model.
- `thinking_limit` caps how many tokens Nano may think before it must answer, for example 48 for a voice assistant. A request that sets its own limit, or asks for `high` or `max`, keeps its choice. Zero, the default, sets no limit.
- `idle_load` lets a model use spare GPU memory when no request is queued, generating or streaming. `--idle-after-s` sets the wait, 30 seconds by default. Lower `idle_order` values go first. Unranked models follow, with ties resolved in configuration order. The server skips models that cannot fit. An idle load never evicts another model. Turning it off cancels a pending load and leaves an existing resident alone.
- `--idle-load NAME` selects a model at startup. Repeat for multiple models. A saved setting takes precedence.
- `cache` defaults to `f16` for Qwen3.5 in fast mode and to `f32` for every other model. Exact Qwen3.5 always runs with `f32`. An `f32` already in the settings file counts as chosen and stays. At start the server prints one line for each compatible model with the format in use and where it came from, for example `cache=f32 from=settings file`. The `f16` option stores GPU attention history in half precision on Qwen3.5 and Qwen4. It uses llama.cpp’s default cache precision and can change close calls. Use `--cache f16` as the startup default for compatible models. Other models in a mixed server keep `f32`. A per-model request for an unsupported format returns 400. Requests already queued retain their cache format. The next request with a different format reloads the device state. The server reserves card memory for the format chosen at the start, so `f16` leaves more of the card to other programs. If a change from `f16` to `f32` needs more than was reserved, it is saved and counts from the next start; until then the chats go on in `f16`, and `cache_next` and `cache_next_why` in `/health/models` say so. Sending `f16` again takes it back.
- `overflow` defaults to `swap`, also selected by `--overflow swap`. This permits eviction of idle models. On supported Qwen4 GPU models, `ram` keeps the loop core on the GPU and uses mapped host weights for the remaining blocks when the requested models cannot fit together. The server tries full residency, then reduces the per-block expert pool from 248 down to 64 in steps of eight on a 256-expert model. Health reports `expert_pool`, with zero for full placement, and `expert_locked_mib` for page-locked host storage. The default uses the page cache. Add `--lock-experts` to try locking host weights for RAM overflow. If registration fails, the server logs the reason and reads the mapped weights. A RAM plan that still exceeds the available memory returns 503. Use `--overflow ram` to set the startup default for compatible models.
- `host_tier_mib` caps the page-locked host memory used for Nano GPU experts. It defaults to 8192 MiB for supported Nano GPU models, or less if fewer experts are missing from the card, and zero elsewhere. Explicit settings override both defaults. Set it to zero to disable it. The first demand request can register space for up to 64 experts. A budget of 192 MiB covers that first piece on the full model. If direct reads or registration are unavailable, the server logs the reason and uses mapped weights. The server caps initial registration and checks each additional piece against the configured reserve (16 GiB by default). While idle it can add empty slots for later misses, even with learned filling disabled. No ranking or file reads are needed to grow the cache this way. `host_tier_limit_mib` reports the effective cap. `host_tier_used_slots` counts occupied slots, `host_tier_slots` counts all allocated slots and `host_tier_next_bytes` is the size of the next possible allocation. Growth stops between pieces when any model receives a request. Below the reserve the server pauses growth and keeps existing slots usable. If available RAM falls below both the reserve and 6 GB, it releases the tier once any active request finishes. Health shows `host_tier_ready_mib` in whole MiB and cumulative `host_tier_hits` and `host_tier_reads` since the tier opened. A model can keep this tier when its GPU region is evicted. Health reports `host_tier_held` while the cache waits for the model’s next request. Its locked memory still counts against available RAM, including when another model uses RAM overflow. Changing the budget discards a held tier. Setting it to zero, forgetting everything, replacing the source file or running short of RAM releases it. After a pause, growth waits until at least 256 MiB above the reserve is available.
- `--routing MODEL=FILE` supplies a list for Nano's RAM cache. `--routing-slots MODEL=FILE` supplies a list for empty GPU expert slots. The same list decides how many slots each expert block gets within the memory `--nano-slots` stands for. Repeat each option for other models. Use a `hemo-routing 1` header followed by lines of `block expert count` in priority order. The RAM list can start before Nano first reaches the card. Once Nano is resident, empty card slots take priority over RAM. These steps begin as soon as the server is idle, independently of `--idle-after-s`. Any new request pauses the work between steps.
- With both lists and enough RAM for the remaining experts plus allocation overhead, Nano protects the highest card slots after idle filling. Sixteen slots per block rotate through visitors. RAM covers these visitors and all other unprotected experts, including those absent from the lists. While the model is parked, RAM follows the hot list. Uploads can reuse these slots. After placement the server fills RAM from the actual card complement. Requests during filling can still read from the file. Smaller stores retain normal replacement.
- For a warm run, set `idle_load` on the Nano row and use `--idle-after-s 0` for immediate loading. Wait for `host_tier_covered` on the idle model, with `host_tier_held` and `host_tier_filling` both false. Coverage checks every expert against protected card slots and RAM. A parked, paused or undersized cache can finish filling without complete coverage.
- Nano request logs count routes served on the card, RAM hits and expert reads from the model file. Repeated routes sharing an upload count as card hits after the first. File reads can hit the system page cache.
- With a fixed `--routing` list and the host tier enabled, the server can prepare Nano while it is off the card. When idle, it reads the GPU weights outside the expert banks into the system page cache before filling the tier. This uses about 2.7 GB for the full model. The system can reclaim these pages at any time.
- The automatic RAM budget is 8192 MiB whether the model is on the card or waiting in RAM. An explicit `host_tier_mib` overrides it, including zero to disable filling. The desktop reserve still applies. By default the server reads only the supplied lists, keeps no learned expert counts and writes no ranking files. Forgetting everything releases the RAM cache and deletes learned counts. The supplied lists remain available for the next idle period.
- `--learned-fill` enables learning and filling from saved counts. In this mode `--routing` seeds the learned counts and `--routing-slots` still supplies a fixed list. With learning enabled, after a request uses the host tier, the server ranks experts by how often the GPU needed them from the host. During idle time it saves counts alongside the settings file as `SETTINGS.MODEL.routing`. A private temporary file (mode 0600) replaces the old file by atomic rename. The first line records a format version, file identity and checksum. Damaged counts or a mismatch with the current model are logged once and ignored. Each line after `hemo-routing 1` holds the block, expert and count. These files contain no prompts, tokens or ordered traces. Health shows `host_tier_known` for the ranked expert count, `host_tier_steps` for fill attempts and `host_tier_filling` while more steps are pending. Saved counts take precedence on restart. After the idle delay, each maintenance tick fills up to eight experts or grows the tier by one piece within its budget. A new request interrupts this work between steps. A failed fill leaves the existing tier usable.
- `fast`: fast mode is on for models that have one. It rounds a little, as llama.cpp does, so some answers are worded differently. Use `--exact` for full precision; it reads and writes slower, and writing slows a little more the longer the chats may get (`--context`). In one check on an RTX 3090, Qwen3.5 9B and Gemma 4 12B each answered 62 short questions that have one right answer. Fast mode got 121 of 124 right, full precision 122; the one between them was cut off at 400 tokens. About a third of the replies were worded differently. For longer, open answers it was about half (7 of 15 the same). Files with Q4_1 or Q5_1 weights start at full precision, because fast mode has not been timed with them yet; `--fast` turns it on for them too. If you choose a mode for a model in its settings, that choice is saved and beats the flags. The log and `mode_why` in `/health/models` say which mode runs, why, and how to change it. After a change the next answer takes longer once. Your chats and models stay, and the server builds its saved starts again. Short prompts and writing may gain nothing. It selects int8 products for supported Nano, Qwen3.5, Qwen4, LLaMA and Dory 2 GPU models. Nano uses them only to read 64 tokens or more at once. Shorter calls run exact products and still report `int8`, the mode selected for the reply. Qwen4 can also use it for single-token decoding. Batch boundaries can affect fast results. It can change the generated tokens. Queued requests keep their original setting. The next request in a different mode reloads the model and starts a fresh sequence. A CPU fallback reports the CPU mode.
- `draft` enables speculative decoding with a plain Qwen4 CPU model that contains a NextN layer. It requires a whole greedy response with no grammar, stop strings or repeat penalty. The target verifies proposals in batches, using fresh histories for each request. Prefill time includes the first greedy pick and draft catch-up. Decode rates count all target evaluations, including rejected proposals. The first decode time covers the first verification round.
- Requests to enable unsupported modes, including `prefer_loaded`, return 400. A response with zero expert substitutions reports that count explicitly.

## For developers

| Flag | Default | What it does |
| --- | --- | --- |
| `--switch-probe` | Off | Time three streamed replies across two models on a free local port and exit. |

Use `--switch-probe` with exactly two models for a short benchmark. It starts an ephemeral loopback listener, streams three greedy replies in first, second, first order, prints microseconds to the first data event and to completion, then exits. The first event includes queueing, any upload and prefill. It excludes process startup. With `--gpu` each acquisition logs whether the model was already resident, the time to reserve, upload and prepare it, the context limit, planned and used bytes, total reserved bytes and arena capacity. The probe also reports prefill, first sampling and first decode times. The first sample comes from prefill logits. The first decode evaluation produces the next token and can finish after the first event. The probe fails if any response used the CPU. The Qwen4 probe separates binding, planning, disk transfer, loop setup and state allocation. GPU probes alone accept `--gpu-headroom-mib` to override the 512 MiB reserve.

## Checks

```sh
blood check eng-model server
blood lint eng-model server
blood test eng-model server --release --timeout 300 --show-output
```

The tests read local files under `models/` at the workspace root, including `SmolLM2-135M-Instruct-Q8_0.gguf` and the small fabricated fixtures `ref-qwen4/{tiny,loop}.gguf`, `ref-qwen35/tiny.gguf` and `ref-nano/{tiny,chat}.gguf`. A test whose file is absent is skipped. They exercise concurrent loopback streams, whole replies, direct greedy comparisons, cancellation, context limits, prefix counts, loop dispatch, queue saturation, shutdown and simulated admission failure. The Qwen4 eviction test requires both `HEMO_GPU_TEST=1` and `HEMO_SUSPEND_TEST=1`. It forces a switch to Nano, then compares state and continuation logits across two batch sizes and context limits for plain and three-pass models with both cache formats. The optional LLaMA device round trip requires `HEMO_GPU_TEST=1` and GPU coordination. Its default early return does not exercise the GPU.
