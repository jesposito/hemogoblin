# eng-model

Keep a file or an ordered pair of shards mapped with `eng_model.open(paths)?`. For a Qwen4 loop, put the add-on last and pass the number of passes as the second argument. Use one entry in the list per model.

```blood
let files = Vec.new_linear<eng_model.Files>()
defer { files.drain_with { move f => f.close() } }
files.push_linear(eng_model.open(["nano.gguf"])?)
files.push_linear(eng_model.open(["qwen4.gguf", "qwen4-loop.gguf"], 2)?)
let answer = eng_model.with_models(files.view_linear(), 1) { models =>
    // Both mappings and all bound matrices stay valid throughout this call.
    try {
        let ids = models[0].text.chat([eng_tokens.Message { role: "user", content: "hello" }])?
        let state = models[0].new_state()?
        let first = forward.greedy(models[0].eval(mut state, ids)?)
        models[0].text.words.decode([first])
    } catch { eng_model.Error { message } => message }
}?
```

The optional third argument to `with_models` selects GGML activation rounding for Qwen4, Qwen35, Gemma 4, Inkling 2 and the generic CPU decoder. The fourth argument limits the context at binding time. Pass the limit the server will actually use. Zero uses the length in the file. Phi-3 chooses its short or long RoPE factors at this point. The callback receives models in input order. The separate mapping and binding stages keep the owners alive for the borrowed matrices. `model.family()` reports the bound decoder family. The decoder, CPU history and device state are tagged unions.

- Inkling 2 runs on the processor or a card, with or without its loop. The file sets the number of passes. It has no fast mode, so `device_bytes` and `upload` refuse one.
- Muse Glimmer shares the Gemma 4 decoder and reports `.Gemma4`. Both run on the card, exact or `fast`. A prompt that does not extend the current one starts from its first token there.
- Models accepted by `engine.config` use `engine.mapped_at` and report `.Llama`. This covers the generic forward path, including Qwen2, Qwen3 and Phi-3. On the card, `device_bytes` accepts what `eng_gpu.plan_gguf` does: Qwen2, Qwen3, Gemma 3 and Phi-3 among them. The hybrid layouts go through `arch.describe` or `arch.split`. Only Qwen4 supports two shards or a loop add-on. Nano draft files are rejected.
- `text.words` is the tokenizer. `text.chat` renders the embedded template with the tool definitions and generation prompt. Its optional `now` argument supplies local time to templates that use `strftime_now`. The optional `reasoning_effort` string goes to Inkling 2 and Muse Glimmer templates and to Nano for `low`, `high` and `max`. Nano `off` starts the answer after an empty thinking block. When a Qwen fixture lacks a template, it uses ChatML. When the template and tokenizer both prepend BOS, the first token is kept only once. A missing tokenizer is an error. Control tokens typed by a user, returned by a tool or quoted by the assistant stay text; an assistant message may hold its own reasoning and tool call markers, and system text any token. `text.stop` contains every token that ends a reply in the vocabulary; for `qwen4exp` the GGUF EOS ID and `<|endoftext|>`.
- `eval` accepts a nonempty token slice, advances the supplied state, and returns the final row of logits. Use `forward.greedy`, `forward.sample` or `engine.drive` on those logits. Drop the state after an evaluation failure.
- `State` implements `slots.State`. A snapshot owns a full copy. LLaMA can shorten its attention history in place. Recurrent models can keep their current position or restore a checkpoint.
- The generic GPU decoder hands the entire new suffix to the driver. Only the last token needs a vocabulary projection and a logit download. Qwen3.5 uses batches of up to 512 tokens for both planning and evaluation. Its optional fast mode uses int8 activations where supported.
- `device.eval_checked(model, mut session, ids, true) { => cancelled() }?` checks for cancellation after each completed prompt chunk that has more input to follow. Qwen4 computes and downloads scores for the last chunk only. Discard the sequence on failure. A hybrid decoder may already have advanced its recurrent state.
- `device_bytes` estimates a reservation. After reserving a region with `eng_gpu.Session`, call `model.upload(mut session, context)?`. Activate that region before `device.prepare(prompt)?` and each `device.eval(model, mut session, ids)?`. Call `device.close_tier(mut session)?` before dropping a region or closing the session, including on error. This releases any open expert files and page-locked memory. The mappings and CPU bindings stay open across switches. Pass the same optional `fast` flag to both `device_bytes` and `upload` for reduced precision. `device.fast()` reports the mode actually in use. For Nano, pass the same expert count to `device_bytes` and `UploadOptions.expert_slots` on `upload`. Qwen4 uses direct first-shard reads on Linux, with buffered retry when the filesystem rejects direct I/O. Keep the file path and contents unchanged through `Files.close`. A failed upload invalidates its region. Drop that region before retrying.

For Qwen4 GPU models pass the same prompt row limit, cache format and expert pool size to `device_bytes` and the corresponding fields of `UploadOptions`. The default cache is F32. The experimental F16 cache can change close decisions. A pool size of zero keeps all expert weights resident. A smaller nonzero pool must hold at least one token's experts in each non-core block. The remaining weights use the page cache by default. Set `UploadOptions.lock_experts` to try locking them in host memory. `device.locked` reports the bytes registered. If registration fails, the state uses the original mapping.

With RAM overflow enabled, a Qwen4 model without a loop first tries to
keep all experts resident at the requested prompt size. If a pool in the
last block covers the shortfall, the server chooses the largest such pool
that fits alongside the other models. It keeps a spare slot for exchanges.
A larger shortfall uses the existing multi-block plan. Looped models keep
their loop core resident. For a final-block pool, pass `.Last` as the
`pool_layout` in both `device_bytes` and `UploadOptions`.

For an idle Qwen4 or Nano sequence, `device.suspend(mut session, mut shelf, owner)?` saves the live prefix into a byte-limited `Shelf<DeviceImage>`. Use the session reservation key as `owner`. On a new, activated device, call `device.resume(mut session, mut shelf, owner, prompt, context)?` before `prepare`. The return value counts restored tokens. The shelf consumes an image once, including on prefix mismatch. A transfer error permits a cold prefill. Call `shelf.clear()` on shutdown and `device.forget()` before dropping a device to clear its token IDs.

To erase a live conversation while retaining loaded weights, activate the region and call `device.erase(mut session)?`. This clears the decoder and waits for transfer buffers. On any error close the session. Separately call `marks.cut(owner, 0)` and `shelf.forget(owner)` for retained host copies. On CPU, pass `{ state => state.wipe() }` to `manager.clear` to visit every snapshot.

For rewind support, keep a shared `Marks<DeviceMark>` and call `device.start` instead of separate resume and prepare calls. The model only reuses a checkpoint inside an exact match of the evaluated IDs. Split prefill at `next_boundary`, using `text.reply_start` to exclude the Qwen assistant header and the thinking block after it, then evaluate the header to get logits. The server joins two plain intervals for a wide fast Nano pass and calls `device.eval_keep`; it enters the returned inside place at its own position after the whole pass succeeds. Call `device.mark` at each whole-call boundary while the matching region is active. `model.keeps_places()` tells whether a family has checkpoints on the card: Qwen4, Qwen3.5 and Nano. Checkpoints survive a Qwen4 or Nano switch only when its full saved conversation also survives. Qwen3.5 has no saved conversation yet and reads the chat again after a switch. Keep the combined checkpoint and image usage within the host budget and trim both on shutdown.

A `Start<DeviceImage>` per model keeps up to two shared beginnings for Nano chats, oldest first. After `device.start`, call `device.use_start` for every request: it wipes a start of another file or mode, and restores the longest fitting one into an empty sequence. Call `device.follow_start` with the free memory before reading a prompt, stop at the position it returns and call `device.keep_start` there. Wipe it with the model's checkpoints.

For Nano, `device.set_tier(mut session, model, budget)?` opens or resizes a host tier with a byte limit. Zero turns it off. `device.host_usage()` returns the registered bytes, hits and reads. `device.misses()` reports cumulative per-expert misses since opening the tier. During idle periods, pass a descending list of block and expert pairs to `device.fill_step(mut session, ranked)?`, then an empty list on subsequent steps until it returns false. Recheck for waiting requests between steps.

For fixed routing, `host_cache.seed_step` can open a tier from a bound model before it has a device allocation. `device.attach_tier` checks the source and budget before taking it. `device.seed_step` starts fixed card and host lists once per tier and resumes them on subsequent calls. Each step processes up to eight experts or grows one piece. Call only while idle, check available RAM and pending requests before each step, and use `track = false` to disable per-expert statistics.

For plain Qwen4 CPU models with a NextN layer, `model.can_draft()` reports whether the draft decoder is available. `model.draft(prompt, limit, ready, cancelled)?` uses new histories, reports readiness after target prefill and draft catch-up, and checks cancellation between rounds. It returns verified IDs including a final EOS when present, and a count of evaluated target positions including rejected proposals.

Run `blood check eng-model`, `blood lint eng-model` and `blood test eng-model` from the workspace root with the fixtures listed in the server README. These tests exercise CPU decoders. The Phi-3 test checks factor selection against the tiny tokenizer-free fixture in `engine/testdata`. They do not measure GPU parity or switching speed.

GPU weights load in pieces of at most 16 MiB, for every supported model and for the first experts of a Qwen4 pool. The loader copies fully cached pieces from the mapping and uses direct reads for the rest. If the kernel cannot report the cached share, it uses direct reads throughout. Filesystems without direct I/O fall back to buffered reads. Tracing reports bytes and time for each path. A changed model file fails verification.
